"""Prepare a post-process, pre-metrology example from Zenodo 23442538 (Mević et al.)."""
from pathlib import Path

import pandas as pd

from osaf.process_prediction.dataset import load_config
from scripts.download_company_a import NAME


def main() -> None:
    cfg = load_config(Path("configs/company_a_process_prediction.json"))
    raw = pd.read_csv(Path("data/company_a") / NAME, sep=";", skiprows=1)
    usable = raw.loc[raw["quality_thickness"] != "bad", cfg.training_columns].copy()
    usable["runstart"] = pd.to_datetime(usable["runstart"], errors="raise")
    usable = usable.sort_values("runstart")
    # Keep the latest five distinct timestamps entirely outside model development.
    boundary = usable["runstart"].drop_duplicates().iloc[-5]
    training = usable[usable["runstart"] < boundary]
    new = usable.loc[usable["runstart"] >= boundary, cfg.inputs]
    training.to_csv(cfg.train_csv, index=False)
    new.to_csv(cfg.predict_csv, index=False)
    print(f"원본 {len(raw)}행, 품질 제외 {len(raw)-len(usable)}행, 비교용 {len(training)}행, 신규 예측 {len(new)}행")


if __name__ == "__main__":
    main()
