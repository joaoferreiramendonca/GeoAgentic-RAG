"""Testes de backoff HTTP 429 (mockado), telemetria JSONL e busca híbrida DuckDB (spatial+vss+fts)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import duckdb

from src.ops.config import GeoAgenticSettings
from src.ops.gemini_client import ProactiveRPMThrottle, ResilientGeminiClient
from src.ops.telemetry import trace_agent_run


class SimulatedRateLimitError(Exception):
    """Simula exceção HTTP 429 RESOURCE_EXHAUSTED da SDK google-genai."""

    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED: Quota exceeded") -> None:
        super().__init__(message)
        self.code = 429


def test_gemini_client_retries_on_429_and_tracks_finops(tmp_path: Path) -> None:
    """Valida exponential backoff no 429 sem gastar cota real e contabiliza tokens/telemetria."""
    settings = GeoAgenticSettings(
        google_api_key="fake-test-key",
        gemini_max_rpm=60,
        gemini_max_retries=4,
        traces_log_path=tmp_path / "traces.jsonl",
    )

    mock_sdk_client = MagicMock()
    success_resp = SimpleNamespace(
        text="Setor S-04 possui risco R4.",
        usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=35),
    )
    mock_sdk_client.models.generate_content.side_effect = [
        SimulatedRateLimitError(),
        SimulatedRateLimitError(),
        success_resp,
    ]

    client = ResilientGeminiClient(settings=settings, client=mock_sdk_client)

    @trace_agent_run(log_path=settings.traces_log_path)
    def run_mock_agent(question: str) -> str:
        return client.generate_text(question)

    with (
        patch.object(client.throttle, "acquire", return_value=0.0),
        patch("tenacity.nap.time.sleep", return_value=None) as mocked_sleep,
    ):
        answer = run_mock_agent("Qual o risco do setor S-04?")

    assert answer == "Setor S-04 possui risco R4."
    assert mock_sdk_client.models.generate_content.call_count == 3
    assert mocked_sleep.call_count == 2
    assert client.stats.total_requests == 1
    assert client.stats.total_retries == 2
    assert client.stats.input_tokens == 120
    assert client.stats.output_tokens == 35
    assert settings.traces_log_path.exists()
    trace_line = settings.traces_log_path.read_text(encoding="utf-8").strip()
    assert '"retries_count": 2' in trace_line


def test_proactive_throttle_enforces_rpm_spacing() -> None:
    """Garante que chamadas consecutivas respeitem o intervalo mínimo derivado de max_rpm."""
    throttle = ProactiveRPMThrottle(max_rpm=12)  # intervalo mínimo = 5.0s
    with patch("src.ops.gemini_client.time.sleep") as mock_sleep:
        throttle.acquire()
        throttle.acquire()
        assert mock_sleep.call_count >= 1
        slept_arg = mock_sleep.call_args[0][0]
        assert 4.5 <= slept_arg <= 5.1


def test_duckdb_hybrid_spatial_vss_fts_query() -> None:
    """Testa consulta híbrida combinando ST_Intersects (spatial), cosseno (vss) e BM25 (fts)."""
    con = duckdb.connect(":memory:")
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("INSTALL vss; LOAD vss;")
    con.execute("INSTALL fts; LOAD fts;")

    con.execute(
        """
        CREATE TABLE geo_docs (
            doc_id VARCHAR PRIMARY KEY,
            layer_name VARCHAR,
            content VARCHAR,
            geom GEOMETRY,
            embedding FLOAT[4]
        );
        """
    )

    con.execute(
        """
        INSERT INTO geo_docs VALUES
        (
            'doc_paulista_r4',
            'Setores',
            'Setor S-04 em Paulista com alto risco de deslizamento planar em talude.',
            ST_GeomFromText('POLYGON((-34.88 -7.95, -34.86 -7.95, -34.86 -7.93, -34.88 -7.93, -34.88 -7.95))'),
            [0.9, 0.1, 0.0, 0.0]::FLOAT[4]
        ),
        (
            'doc_distante_r1',
            'Setores',
            'Area plana estavel sem ocorrencia de deslizamento.',
            ST_GeomFromText('POLYGON((-36.00 -8.30, -35.98 -8.30, -35.98 -8.28, -36.00 -8.28, -36.00 -8.30))'),
            [0.1, 0.9, 0.0, 0.0]::FLOAT[4]
        );
        """
    )

    con.execute("PRAGMA create_fts_index('geo_docs', 'doc_id', 'content', overwrite=1);")

    query_point_wkt = "POINT(-34.8731 -7.9408)"
    query_vec = [0.95, 0.05, 0.0, 0.0]

    rows = con.execute(
        """
        WITH scored AS (
            SELECT
                doc_id,
                array_cosine_similarity(embedding, ?::FLOAT[4]) AS vec_score,
                fts_main_geo_docs.match_bm25(doc_id, 'deslizamento Paulista') AS bm25_score
            FROM geo_docs
            WHERE ST_Intersects(geom, ST_GeomFromText(?))
        )
        SELECT doc_id, vec_score, bm25_score
        FROM scored
        ORDER BY (0.6 * vec_score + 0.4 * COALESCE(bm25_score, 0.0)) DESC;
        """,
        [query_vec, query_point_wkt],
    ).fetchall()

    assert len(rows) == 1
    assert rows[0][0] == "doc_paulista_r4"
    assert rows[0][1] > 0.98
    assert rows[0][2] is not None and rows[0][2] > 0
    con.close()
