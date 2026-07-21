"""
Efficient loaders for the Yelp Academic Dataset (JSON Lines).

Files are streamed line-by-line to avoid loading multi-GB dumps into memory.
Optional city / size filters keep local experiments tractable.

Dataset location is resolved automatically via ``src.download_data``
(Kaggle Hub); no manual ``archive/`` copy is required.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from tqdm import tqdm

import config
from src.download_data import dataset_paths


@dataclass
class YelpInteractions:
    """Container for filtered user–business interactions and metadata."""

    # Parallel lists describing positive edges (user_idx -> business_idx)
    user_indices: list[int] = field(default_factory=list)
    business_indices: list[int] = field(default_factory=list)
    ratings: list[float] = field(default_factory=list)

    user_id_to_idx: dict[str, int] = field(default_factory=dict)
    business_id_to_idx: dict[str, int] = field(default_factory=dict)
    idx_to_user_id: dict[int, str] = field(default_factory=dict)
    idx_to_business_id: dict[int, str] = field(default_factory=dict)

    # Lightweight business metadata for exploration notebooks
    business_meta: dict[str, dict] = field(default_factory=dict)

    @property
    def num_users(self) -> int:
        return len(self.user_id_to_idx)

    @property
    def num_businesses(self) -> int:
        return len(self.business_id_to_idx)

    @property
    def num_interactions(self) -> int:
        return len(self.user_indices)

    def summary(self) -> str:
        return (
            f"Users: {self.num_users:,} | "
            f"Businesses: {self.num_businesses:,} | "
            f"Interactions: {self.num_interactions:,}"
        )


def _iter_json_lines(path: Path) -> Iterator[dict]:
    """Yield parsed JSON objects from a JSON Lines file."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_businesses(
    path: Path | None = None,
    city_filter: list[str] | None = None,
) -> dict[str, dict]:
    """
    Load businesses, optionally restricted to a set of cities.

    Returns
    -------
    dict
        Mapping business_id -> selected metadata fields.
    """
    path = path or dataset_paths()["business"]
    city_filter = city_filter if city_filter is not None else config.CITY_FILTER
    cities = {c.lower() for c in city_filter} if city_filter else None

    businesses: dict[str, dict] = {}
    for row in tqdm(_iter_json_lines(path), desc="Loading businesses"):
        if cities and (row.get("city") or "").lower() not in cities:
            continue
        businesses[row["business_id"]] = {
            "name": row.get("name"),
            "city": row.get("city"),
            "stars": row.get("stars"),
            "review_count": row.get("review_count", 0),
            "categories": row.get("categories"),
        }
    return businesses


def load_reviews(
    path: Path | None = None,
    allowed_business_ids: set[str] | None = None,
    min_rating: float | None = None,
    max_reviews: int | None = None,
) -> list[dict]:
    """
    Stream reviews and keep those that match filters.

    Only fields needed for graph construction are retained.
    """
    path = path or dataset_paths()["review"]
    min_rating = config.MIN_RATING if min_rating is None else min_rating
    max_reviews = config.MAX_REVIEWS if max_reviews is None else max_reviews

    reviews: list[dict] = []
    for row in tqdm(_iter_json_lines(path), desc="Loading reviews"):
        if allowed_business_ids is not None and row["business_id"] not in allowed_business_ids:
            continue
        if row.get("stars", 0) < min_rating:
            continue

        reviews.append(
            {
                "user_id": row["user_id"],
                "business_id": row["business_id"],
                "stars": float(row["stars"]),
                "date": row.get("date"),
            }
        )
        if max_reviews is not None and len(reviews) >= max_reviews:
            break

    return reviews


def _filter_by_degree(
    reviews: list[dict],
    min_user_reviews: int,
    min_business_reviews: int,
) -> list[dict]:
    """
    Drop cold-start users/businesses below minimum interaction counts.

    Iterates until the set of edges is stable (removing one side can orphan
    the other).
    """
    current = reviews
    while current:
        user_counts: dict[str, int] = defaultdict(int)
        business_counts: dict[str, int] = defaultdict(int)
        for r in current:
            user_counts[r["user_id"]] += 1
            business_counts[r["business_id"]] += 1

        keep_users = {u for u, c in user_counts.items() if c >= min_user_reviews}
        keep_businesses = {
            b for b, c in business_counts.items() if c >= min_business_reviews
        }
        filtered = [
            r
            for r in current
            if r["user_id"] in keep_users and r["business_id"] in keep_businesses
        ]
        if len(filtered) == len(current):
            return filtered
        current = filtered
    return current


def build_interactions(
    city_filter: list[str] | None = None,
    max_reviews: int | None = None,
    min_rating: float | None = None,
    min_user_reviews: int | None = None,
    min_business_reviews: int | None = None,
) -> YelpInteractions:
    """
    End-to-end pipeline: load businesses → stream reviews → filter → index.

    When ``max_reviews`` is set we oversample before degree filtering so
    cold-start removal still leaves a usable graph, then subsample back down.

    Returns a :class:`YelpInteractions` ready for graph construction.
    """
    min_user_reviews = (
        config.MIN_USER_REVIEWS if min_user_reviews is None else min_user_reviews
    )
    min_business_reviews = (
        config.MIN_BUSINESS_REVIEWS
        if min_business_reviews is None
        else min_business_reviews
    )
    max_reviews = config.MAX_REVIEWS if max_reviews is None else max_reviews

    businesses = load_businesses(city_filter=city_filter)
    if not businesses:
        raise RuntimeError(
            "No businesses loaded. Check CITY_FILTER in config.py / dataset download."
        )

    # Oversample so degree filters have enough mass to keep repeat users.
    load_cap = None if max_reviews is None else max_reviews * 8
    reviews = load_reviews(
        allowed_business_ids=set(businesses.keys()),
        min_rating=min_rating,
        max_reviews=load_cap,
    )
    if not reviews:
        raise RuntimeError("No reviews matched the current filters.")

    filtered = _filter_by_degree(reviews, min_user_reviews, min_business_reviews)
    if not filtered and (min_user_reviews > 1 or min_business_reviews > 1):
        print(
            "Warning: degree filters removed all edges; "
            "retrying with min_user_reviews=1, min_business_reviews=1."
        )
        filtered = _filter_by_degree(reviews, 1, 1)
    if not filtered:
        raise RuntimeError(
            "All interactions removed by degree filters. "
            "Increase MAX_REVIEWS or relax city / rating filters."
        )

    # Cap final edge count after filtering for reproducible experiment sizes.
    if max_reviews is not None and len(filtered) > max_reviews:
        rng = random.Random(config.SEED)
        filtered = rng.sample(filtered, max_reviews)
    reviews = filtered

    user_ids = sorted({r["user_id"] for r in reviews})
    business_ids = sorted({r["business_id"] for r in reviews})

    user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    business_id_to_idx = {bid: i for i, bid in enumerate(business_ids)}

    # Deduplicate: keep highest rating per (user, business) pair.
    best: dict[tuple[int, int], float] = {}
    for r in reviews:
        u = user_id_to_idx[r["user_id"]]
        b = business_id_to_idx[r["business_id"]]
        key = (u, b)
        stars = r["stars"]
        if key not in best or stars > best[key]:
            best[key] = stars

    user_indices, business_indices, ratings = [], [], []
    for (u, b), stars in best.items():
        user_indices.append(u)
        business_indices.append(b)
        ratings.append(stars)

    return YelpInteractions(
        user_indices=user_indices,
        business_indices=business_indices,
        ratings=ratings,
        user_id_to_idx=user_id_to_idx,
        business_id_to_idx=business_id_to_idx,
        idx_to_user_id={i: uid for uid, i in user_id_to_idx.items()},
        idx_to_business_id={i: bid for bid, i in business_id_to_idx.items()},
        business_meta={bid: businesses[bid] for bid in business_ids if bid in businesses},
    )


if __name__ == "__main__":
    data = build_interactions()
    print(data.summary())
