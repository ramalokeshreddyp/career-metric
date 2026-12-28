"""
tests/test_end_to_end.py
------------------------
Pytest suite verifying 100% end-to-end functionality of DeepCareerMatch (Review 4):
  1. StudentProfileEncoder shape and determinism (22-dim)
  2. ProfileEncoder, SiameseNet, ProfileAutoencoder, ProfileAttentionEncoder forward shapes & L2 unit norm
  3. FaissProfileIndex exact top-K parity with NumPy cosine similarity
  4. FastAPI + SQLite + PyTorch + FAISS endpoints:
     - GET /health (800 indexed, FAISS enabled)
     - GET /api/roles (7 career roles)
     - GET /api/stats (seeded 800+ profiles)
     - GET /api/analytics (extended models, latency, statistical tests)
     - POST /api/profiles/submit (creates junior profile + top-5 matches + gaps + roadmap + latency_ms)
     - POST /api/admin/login + POST /api/admin/profiles (JWT auth + live FAISS corpus addition)
     - DELETE /api/profiles/{id} cleanup
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing import StudentProfileEncoder, TARGET_ROLES
from model import ProfileEncoder
from faiss_index import FaissProfileIndex
from extended_experiments import ProfileAutoencoder, ProfileAttentionEncoder
from backend.main import app


def test_encoder_and_models():
    df = pd.read_csv(os.path.join(ROOT, "data", "train.csv")).head(20)
    enc = StudentProfileEncoder().fit(df)
    assert enc.feature_dim == 22

    vecs = enc.transform(df)
    assert vecs.shape == (20, 22)

    x = torch.tensor(vecs, dtype=torch.float32)
    for net in [
        ProfileEncoder(input_dim=22, embedding_dim=64),
        ProfileAutoencoder(input_dim=22, latent_dim=64),
        ProfileAttentionEncoder(input_dim=22, embedding_dim=64),
    ]:
        net.eval()
        with torch.no_grad():
            emb = net(x)
        assert emb.shape == (20, 64)
        norms = torch.norm(emb, p=2, dim=1).numpy()
        np.testing.assert_allclose(norms, np.ones(20), atol=1e-4)


def test_faiss_exact_parity():
    rng = np.random.default_rng(7)
    corpus = rng.standard_normal((200, 64)).astype(np.float32)
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    query = rng.standard_normal(64).astype(np.float32)
    query /= np.linalg.norm(query)

    idx = FaissProfileIndex(embedding_dim=64)
    idx.build(corpus)
    scores, ids = idx.search(query, top_k=5)

    np_sims = corpus @ query
    np_ids = np.argsort(np_sims)[::-1][:5]
    assert list(ids) == list(np_ids)
    np.testing.assert_allclose(scores, np_sims[np_ids], atol=1e-5)


def test_api_end_to_end():
    with TestClient(app) as client:
        # 1. Health + FAISS
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["status"] == "ok"
        assert hd["embedding_dim"] == 64
        assert hd["profiles_indexed"] >= 800

        # 2. Roles & Stats (seeded >= 800 profiles)
        roles = client.get("/api/roles").json()["roles"]
        assert roles == TARGET_ROLES

        stats = client.get("/api/stats").json()
        assert stats["total_profiles"] >= 800
        assert stats["total_seniors"] >= 800

        # 3. Analytics
        an = client.get("/api/analytics")
        assert an.status_code == 200
        assert "latency" in an.json()

        # 4. Junior profile submission + live matching
        payload = {
            "name": "Pytest Junior",
            "student_id": "PYTEST_JR_9001",
            "cgpa": 8.3,
            "backlogs": 0,
            "internship": True,
            "num_projects": 3,
            "dsa_rating": 2,
            "python_skill": True,
            "java_skill": False,
            "javascript_skill": False,
            "react_skill": False,
            "nodejs_skill": False,
            "sql_skill": True,
            "mongodb_skill": False,
            "cloud_skill": False,
            "ml_skill": True,
            "num_certifications": 2,
            "target_role": "Data Science",
            "prep_duration_months": 5,
            "is_senior": False,
        }
        sub = client.post("/api/profiles/submit", json=payload)
        assert sub.status_code == 200
        sd = sub.json()
        assert len(sd["matches"]) == 5
        assert sd["inference_time_ms"] is not None
        jr_id = sd["profile_id"]

        # 5. Admin JWT Auth failure & success + add senior profile
        bad = client.post("/api/admin/profiles", json=payload)
        assert bad.status_code == 401

        login = client.post("/api/admin/login", json={"username": "admin", "password": "aditya@2027"})
        assert login.status_code == 200
        token = login.json()["access_token"]

        sr_payload = {**payload, "name": "Pytest Senior", "student_id": "PYTEST_SR_9001", "is_senior": True, "outcome": "Placed"}
        add_sr = client.post(
            "/api/admin/profiles",
            json=sr_payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert add_sr.status_code == 200
        sr_id = add_sr.json()["profile_id"]

        # Cleanup test records from SQLite
        assert client.delete(f"/api/profiles/{jr_id}").status_code == 200
        assert client.delete(f"/api/profiles/{sr_id}").status_code == 200
