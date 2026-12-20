"""GSPRec music recommendation demo.

The online recommendation endpoint deliberately uses the parameter values
selected on the validation set and stored in artifacts/config.json. Parameter
search is performed offline in the notebook, not by the end user.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.sparse import load_npz

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "artifacts")

# ---------------------------------------------------------------------------
# Load model artifacts produced by the notebook.
# ---------------------------------------------------------------------------
X = load_npz(os.path.join(ART, "X.npz")).tocsr().astype(np.float32)
with np.load(os.path.join(ART, "arrays.npz"), allow_pickle=False) as arrays:
    U = arrays["U"].astype(np.float32)
    eigenvalues = arrays["eigenvalues"].astype(np.float32)
    inv_sqrt_db = arrays["inv_sqrt_db"].astype(np.float32)
    track_ids = arrays["track_ids"].astype(np.int64)
    user_ids = arrays["user_ids"].astype(np.int64) if "user_ids" in arrays.files else None

with open(os.path.join(ART, "config.json"), "r", encoding="utf-8") as file:
    cfg: dict[str, Any] = json.load(file)

best = cfg.get("best", {})
try:
    BEST_C = float(best["c"])
    BEST_W = float(best["w"])
    BEST_PHI = float(best["phi"])
except (KeyError, TypeError, ValueError) as exc:
    raise RuntimeError("config.json harus memuat best.c, best.w, dan best.phi.") from exc

if BEST_W <= 0 or not 0 <= BEST_PHI <= 1:
    raise RuntimeError("Parameter model pada config.json tidak valid.")

n_users, n_items = X.shape
if U.shape[0] != n_users + n_items:
    raise RuntimeError("Dimensi eigenvector tidak sesuai dengan matriks X.")
if inv_sqrt_db.shape[0] != n_users + n_items:
    raise RuntimeError("Dimensi inv_sqrt_db tidak sesuai dengan matriks X.")
if len(track_ids) != n_items:
    raise RuntimeError("Jumlah track_ids tidak sesuai dengan kolom matriks X.")
if user_ids is not None and len(user_ids) != n_users:
    raise RuntimeError("Jumlah user_ids tidak sesuai dengan baris matriks X.")

U_item = U[n_users:, :]
d_i = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
d_u = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
sqrt_di = np.sqrt(np.maximum(d_i, 1e-12))
inv_sqrt_du = 1.0 / np.sqrt(np.maximum(d_u, 1e-12))
Q_bp = U_item / sqrt_di[:, None]  # D_I^(-1/2) U_I
X_tilde_u = X.multiply(inv_sqrt_du[:, None]).tocsr()

lambda_min = float(eigenvalues.min())
lambda_max = float(eigenvalues.max())
if lambda_max > lambda_min:
    lambda_bar = (eigenvalues - lambda_min) / (lambda_max - lambda_min)
else:
    lambda_bar = np.zeros_like(eigenvalues)

# Track lookup and optional metadata.
id_to_col = {int(track_id): index for index, track_id in enumerate(track_ids)}
names = {
    int(track_id): {"name": f"Track #{int(track_id)}", "artist": ""}
    for track_id in track_ids
}
meta_path = os.path.join(ART, "tracks.csv")
if os.path.isfile(meta_path):
    metadata = pd.read_csv(meta_path).fillna("")
    required_metadata_columns = {"track_idx", "name", "artist"}
    if required_metadata_columns.issubset(metadata.columns):
        for row in metadata.itertuples(index=False):
            track_id = int(row.track_idx)
            if track_id in names:
                names[track_id] = {"name": str(row.name), "artist": str(row.artist)}

by_popularity = np.argsort(-d_i, kind="stable")


def card(col: int, score: float | None = None) -> dict[str, Any]:
    track_id = int(track_ids[col])
    item: dict[str, Any] = {
        "id": track_id,
        **names[track_id],
        "listeners": int(d_i[col]),
    }
    if score is not None:
        item["score"] = float(score)
    return item


def bandpass_response(c: float, w: float) -> np.ndarray:
    """Gaussian band-pass response over the retained normalized eigenvalues."""
    return np.exp(-((lambda_bar - c) ** 2) / w).astype(np.float32)


def recommend(liked_cols: list[int], k: int) -> dict[str, Any]:
    """Fold in a new user's selected tracks and return scores plus trace details."""
    unique_cols = sorted(set(int(col) for col in liked_cols))
    if not unique_cols:
        raise ValueError("Pilih minimal satu lagu yang dikenal model.")
    if len(unique_cols) >= n_items:
        raise ValueError("Tidak ada kandidat lagu karena seluruh lagu sudah dipilih.")

    # New-user binary preference signal x.
    x = np.zeros(n_items, dtype=np.float32)
    x[unique_cols] = 1.0

    # Band-pass branch: x D_I^(-1/2) U_I G_BP U_I^T D_I^(-1/2).
    g_bp = bandpass_response(BEST_C, BEST_W)
    spectral_before = x @ Q_bp
    spectral_after = spectral_before * g_bp
    f_bp = spectral_after @ Q_bp.T

    # Low-pass fold-in: form the new user's similarity to training users,
    # append x to make x_b, then project through the stored low-frequency basis.
    x_t = x / np.sqrt(max(float(x.sum()), 1e-12))
    c_new = np.asarray(X_tilde_u @ x_t, dtype=np.float32).ravel()
    x_b = np.concatenate([c_new, x]) * inv_sqrt_db
    f_lp = ((x_b @ U) @ U_item.T) * sqrt_di

    # Fixed fusion weight selected during validation tuning.
    final_scores = np.asarray(BEST_PHI * f_bp + (1.0 - BEST_PHI) * f_lp, dtype=np.float32)
    bp_scores = np.asarray(f_bp, dtype=np.float32).copy()
    lp_scores = np.asarray(f_lp, dtype=np.float32).copy()
    for scores in (final_scores, bp_scores, lp_scores):
        scores[unique_cols] = -np.inf

    candidate_count = n_items - len(unique_cols)
    k_eff = min(max(1, int(k)), candidate_count)

    def make_ranking(scores: np.ndarray) -> list[dict[str, Any]]:
        ranked = np.argsort(scores)[::-1][:k_eff]
        result = []
        for rank, col in enumerate(ranked, start=1):
            item = card(int(col), float(scores[col]))
            item["rank"] = rank
            result.append(item)
        return result

    ranked_cols = np.argsort(final_scores)[::-1][:k_eff]
    recommendations = []
    for rank, col in enumerate(ranked_cols, start=1):
        item = card(int(col), float(final_scores[col]))
        item["rank"] = rank
        item["bp_score"] = float(bp_scores[col])
        item["lp_score"] = float(lp_scores[col])
        recommendations.append(item)

    component_rankings = {
        "low_pass": make_ranking(lp_scores),
        "band_pass": make_ranking(bp_scores),
        "fusion": make_ranking(final_scores),
    }

    # Show five strongest training-user matches used by the low-pass fold-in.
    similar_rows = np.argsort(c_new)[::-1][: min(5, n_users)]
    similar_users = []
    for row_index in similar_rows:
        if user_ids is None:
            user_label = f"Baris model {int(row_index) + 1}"
            original_id = None
        else:
            original_id = int(user_ids[row_index])
            user_label = str(original_id)
        similar_users.append(
            {
                "user_id": original_id,
                "label": user_label,
                "row_index": int(row_index),
                "similarity_score": float(c_new[row_index]),
            }
        )

    selected_tracks = [card(col) for col in unique_cols]
    return {
        "items": recommendations,
        "rankings": component_rankings,
        "selected_tracks": selected_tracks,
        "calculation": {
            "input": {
                "selected_count": len(unique_cols),
                "vector_length": n_items,
                "nonzero_positions": [int(col) for col in unique_cols],
            },
            "parameters": {
                "c": BEST_C,
                "w": BEST_W,
                "phi": BEST_PHI,
                "eigenpairs": int(len(eigenvalues)),
                "diffusion_depth": int(cfg.get("model", {}).get("diffusion_depth", 2)),
                "alpha": float(cfg.get("model", {}).get("alpha", 0.4)),
            },
            "spectrum": {
                "eigenvalues": eigenvalues.astype(float).tolist(),
                "normalized_eigenvalues": lambda_bar.astype(float).tolist(),
                "filter_response": g_bp.astype(float).tolist(),
                "coefficients_before_filter": np.asarray(spectral_before, dtype=float).tolist(),
                "coefficients_after_filter": np.asarray(spectral_after, dtype=float).tolist(),
                "lambda_min_retained": lambda_min,
                "lambda_max_retained": lambda_max,
                "full_laplacian_spectrum_range": [0.0, 2.0],
            },
            "low_pass": {
                "similar_users": similar_users,
                "similarity_formula": "c_new = X_tilde_U @ (x / sqrt(number_of_selected_tracks))",
            },
            "fusion": {
                "formula": "score = phi * BP + (1 - phi) * LP",
                "phi": BEST_PHI,
                "items": [
                    {
                        "rank": item["rank"],
                        "track_id": item["id"],
                        "name": item["name"],
                        "artist": item["artist"],
                        "bp_score": item["bp_score"],
                        "lp_score": item["lp_score"],
                        "final_score": item["score"],
                    }
                    for item in recommendations
                ],
            },
        },
    }


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
app = FastAPI(
    title="GSPRec Music Recommendation",
    description="Prototype rekomendasi musik dengan Graph Signal Processing.",
    version="1.0.0",
)


class RecommendationRequest(BaseModel):
    track_ids: list[int] = Field(min_length=1, max_length=100)
    k: int = Field(default=10, ge=1, le=50)


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    model_cfg = {
        "diffusion_depth": 2,
        "alpha": 0.4,
        "eigenpairs": int(len(eigenvalues)),
        "parameter_selection": "c dan w melalui 2D grid search; phi melalui tuning pada validation set",
        **cfg.get("model", {}),
    }
    return {
        "best": {"c": BEST_C, "w": BEST_W, "phi": BEST_PHI},
        "model": model_cfg,
        "n_items": n_items,
        "n_users": n_users,
        "n_interactions": int(X.nnz),
        "lambda_min_retained": lambda_min,
        "lambda_max_retained": lambda_max,
        "lam_bar": lambda_bar.astype(float).tolist(),
        "has_names": all(not names[int(track_id)]["name"].startswith("Track #") for track_id in track_ids),
        "metrics": cfg.get("metrics", []),
        "ablation_metrics": cfg.get("ablation_metrics", []),
        "evaluation": cfg.get("evaluation", {}),
    }


@app.get("/api/tracks")
def search_tracks(q: str = "", limit: int = 20, sort: str = "popular") -> list[dict[str, Any]]:
    limit = min(max(int(limit), 1), 50)
    query = q.strip().lower()
    if sort not in {"popular", "unpopular"}:
        raise HTTPException(status_code=400, detail="Sort harus popular atau unpopular.")
    ordered_cols = by_popularity if sort == "popular" else np.argsort(d_i, kind="stable")
    if not query:
        return [card(int(col)) for col in ordered_cols[:limit]]

    hits: list[dict[str, Any]] = []
    for col in ordered_cols:
        track_id = int(track_ids[col])
        metadata = names[track_id]
        if (
            query in metadata["name"].lower()
            or query in metadata["artist"].lower()
            or query == str(track_id)
        ):
            hits.append(card(int(col)))
            if len(hits) >= limit:
                break
    return hits


@app.post("/api/recommend")
def post_recommend(request: RecommendationRequest) -> dict[str, Any]:
    valid_ids = [track_id for track_id in request.track_ids if track_id in id_to_col]
    if not valid_ids:
        raise HTTPException(status_code=422, detail="Lagu tidak dikenali oleh model.")
    cols = sorted({id_to_col[track_id] for track_id in valid_ids})
    try:
        result = recommend(cols, request.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["ignored_track_ids"] = sorted(set(request.track_ids) - set(valid_ids))
    return result


app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE, "static")),
    name="static",
)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(os.path.join(BASE, "static", "index.html"))
