
# =========================================================================
# concrete_serving.py · production scoring module
# Used by batch jobs, APIs and monitoring
# =========================================================================

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

RAW_FEATURES = ["cement", "blast_furnace_slag", "fly_ash", "water", "superplasticizer", "coarse_aggregate", "fine_aggregate", "age"]

class ConcreteStrengthPredictor:
    """ Loads a deployment folder and predicts concrete compressive strength."""

    def __init__(self, folder, log_path=None):
        with open(os.path.join(folder, "model_config.json")) as f:
            self.config = json.load(f)
        self.model = joblib.load(os.path.join(folder, self.config["model_file"]))
        self.log_path = log_path

    def check(self, raw):
        """One list of problems per row. An empty list means the row can be scored."""
        missing = [c for c in RAW_FEATURES if c not in raw.columns]
        if missing:
            raise ValueError(f"Request is missing columns: {missing}")
        problems = []
        for _, row in raw.iterrows():
            row_problems = []
            for col in RAW_FEATURES:
                value = pd.to_numeric(row[col], errors="coerce")
                low, high = self.config["valid_ranges"][col]
                if pd.isna(value):
                    row_problems.append(f"{col} is missing or not a number")
                elif not low <= value <= high:
                    row_problems.append(f"{col}={value} outside [{low}, {high}]")
            problems.append(row_problems)
        return problems

    def value(self, raw):
        """Estimate, range and status for every row."""
        raw = pd.DataFrame(raw).reset_index(drop=True)
        problems = self.check(raw)
        ok = np.array([len(p) == 0 for p in problems])

        estimate = np.full(len(raw), np.nan)
        if ok.any():
            X = raw.loc[ok, RAW_FEATURES].apply(pd.to_numeric)
            estimate[ok] = (self.model.predict(X) * self.config["bias_factor"] * self.config["target_scale"])

        notes = ["; ".join(p) for p in problems]

        w = self.config["interval_pct"]
        result = pd.DataFrame({
            "sample_id": raw["sample_id"] if "sample_id" in raw.columns else raw.index,
            "status": np.where(ok, "scored", "rejected"),
            "estimate_mpa": estimate.round(3),
            "low_mpa":(estimate * (1 - w)).round(3),
            "high_mpa": (estimate * (1 + w)).round(3),
            "note": notes,
            "model_version": self.config["model_version"]})

        if self.log_path:
            self._log(raw, result)
        return result

    def _log(self, raw, result):
        """Append every request and answer to the prediction log (Phase 6 reads it)."""
        record = pd.concat([result, raw[RAW_FEATURES]], axis=1)
        record["predicted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record.to_csv(self.log_path, mode="a", header=not os.path.exists(self.log_path), index=False)
