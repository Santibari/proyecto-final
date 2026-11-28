"""Perfilado de calidad de datos por capa (observabilidad del pipeline)."""
import json

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src import config


def profile(df: DataFrame, name: str, layer: str, extra: dict | None = None) -> dict:
    cols = [c for c in df.columns if not c.startswith("_")]
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first().asDict()
    info = {
        "dataset": name,
        "layer": layer,
        "rows": df.count(),
        "columns": len(cols),
        "nulls": {k: int(v or 0) for k, v in nulls.items()},
        "target_distribution": {
            str(r["target"]): r["count"] for r in df.groupBy("target").count().orderBy("target").collect()
        } if "target" in cols else {},
    }
    if extra:
        info.update(extra)
    out = config.REPORTS / "quality"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{layer}_{name}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info
