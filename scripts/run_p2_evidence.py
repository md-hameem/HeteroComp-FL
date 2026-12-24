"""Protocol v7 P2 evidence sweep runner (modular blocks, Validation-locked pre-Test freeze)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from audit_pilot_v6_preflight import run_centralized_validation_check  # noqa: E402
from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.repro import protocol_sha256  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402
from run_pilot_v6 import compute_target_from_ref  # noqa: E402
from select_stc_best_val import (  # noqa: E402
    STC_BEST_VAL_SCHEMA,
    StcGridJob,
    build_stc_selector_jobs,
    freeze_stc_best_val,
)

P2_CONFIG_SCHEMA = "p2_evidence_config_v1"
P2_ANCHORS_SCHEMA = "p2_val_anchors_v1"
VALID_BLOCKS = (
    "prep_val",
    "main",
    "alpha05",
    "rc_non_iid",
    "radios",
    "ablations",
    "int8_dl",
    "audit_controls",
    "audit_clipped_2b",
    "all",
)
TEST_BLOCKS = ("main", "alpha05", "rc_non_iid", "radios", "ablations", "int8_dl")


@dataclass(frozen=True)
class P2Job:
    """One deterministic Protocol v7 experimental run."""

    block: str
    variant_name: str
    track: str
    alpha: float | None
    dataset: str
    method: str
    seed: int
    radio_speed: str = "100kbps_tight"
    csi_sigma: float = 0.20
    csi_backoff: float = 0.90
    lambda_rd: float = 32.0
    residual_staleness_decay: float = 0.9
    delta_min: float = 0.05
    disable_error_feedback: bool = False
    downlink_int8: bool = False
    skip_test_eval: bool = False

    def run_dir(self, run_root: str | Path) -> Path:
        track_tag = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        return (
            Path(run_root)
            / "p2_evidence"
            / self.block
            / self.radio_speed
            / track_tag
            / self.dataset
            / self.variant_name
            / f"seed_{self.seed}"
        )


def validate_p2_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate Protocol v7 invariants before launching any sweep."""
    p2 = cfg.get("p2_evidence")
    if not isinstance(p2, dict) or p2.get("schema_version") != P2_CONFIG_SCHEMA:
        raise ValueError(f"p2_evidence.schema_version must be {P2_CONFIG_SCHEMA!r}")
    if int((cfg.get("data") or {}).get("outer_split_seed") or -1) != 13:
        raise ValueError("Protocol v7 requires data.outer_split_seed == 13")
    if bool((cfg.get("deadlines") or {}).get("enforce_energy_cap", False)) is not True:
        raise ValueError("Protocol v7 requires deadlines.enforce_energy_cap == true")
    if int(p2.get("round_horizon", 0)) != 200 or int(cfg["federated"]["server_rounds"]) != 200:
        raise ValueError("Protocol v7 requires round_horizon == federated.server_rounds == 200")
    return p2


def load_frozen_stc_best_val(path: str | Path, datasets: list[str]) -> dict[str, Any]:
    """Hard guard: block Test-split runs unless ``stc_best_val_frozen.json`` is valid."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(
            f"Blocked Test-split execution: frozen stc_best_val file missing at {fpath}. "
            "Run `--block prep_val` first."
        )
    payload = json.loads(fpath.read_text(encoding="utf-8"))
    if payload.get("schema_version") != STC_BEST_VAL_SCHEMA:
        raise ValueError(f"Invalid stc_best_val schema in {fpath}")
    by_ds = payload.get("by_dataset_track", {})
    for ds in datasets:
        for trk in ("track_a", "track_b"):
            entry = (by_ds.get(ds) or {}).get(trk)
            if not isinstance(entry, dict) or "ratio" not in entry or "bit_width" not in entry:
                raise ValueError(f"Frozen stc_best_val missing stratum {ds}|{trk} in {fpath}")
    return payload


def _anchor_stratum_key(track: str, alpha: float | None, dataset: str) -> str:
    a_tag = "natural" if alpha is None else f"{float(alpha):g}"
    return f"{track}|alpha={a_tag}|{dataset}"


def _anchor_job_list(cfg: dict[str, Any]) -> list[P2Job]:
    p2 = validate_p2_config(cfg)
    datasets = [str(d) for d in p2["datasets"]]
    seeds = [int(s) for s in p2["seeds"]]
    radio_speed = str(p2["main_radio_speed"])
    sigma = float(p2["csi_sigma"])
    backoff = float(p2["csi_backoff"])
    anchor_method = str(p2.get("anchor_method", "fedavg_ref"))

    track_specs: list[tuple[str, float | None]] = [
        ("track_a", None),
        ("track_b", 0.1),
        ("track_b", 0.5),
        ("rc_non_iid", 0.1),
    ]
    jobs: list[P2Job] = []
    for track, alpha in track_specs:
        for ds in datasets:
            for seed in seeds:
                jobs.append(
                    P2Job(
                        block="anchors_val",
                        variant_name=anchor_method,
                        track=track,
                        alpha=alpha,
                        dataset=ds,
                        method=anchor_method,
                        seed=seed,
                        radio_speed=radio_speed,
                        csi_sigma=sigma,
                        csi_backoff=backoff,
                        lambda_rd=0.0,
                        skip_test_eval=True,
                    )
                )
    return jobs


def build_p2_jobs(cfg: dict[str, Any], block: str) -> list[P2Job]:
    """Build deterministic job list for the requested Protocol v7 block."""
    if block not in VALID_BLOCKS:
        raise ValueError(f"Unknown block {block!r}; expected one of {VALID_BLOCKS}")
    p2 = validate_p2_config(cfg)
    datasets = [str(d) for d in p2["datasets"]]
    seeds = [int(s) for s in p2["seeds"]]
    ab_seeds = [int(s) for s in p2.get("ablation_seeds", [13, 29, 47])]
    main_radio = str(p2["main_radio_speed"])
    extra_radios = [str(r) for r in p2["extra_radio_speeds"]]
    sigma = float(p2["csi_sigma"])
    backoff = float(p2["csi_backoff"])
    lam = float(cfg["compression"].get("lambda_rd", 32.0))

    if block == "prep_val":
        return _anchor_job_list(cfg)

    blocks_to_build = TEST_BLOCKS if block == "all" else (block,)
    jobs: list[P2Job] = []
    for blk in blocks_to_build:
        if blk == "main":
            for t_item in p2["main_tracks"]:
                trk = str(t_item["track"])
                alpha = None if t_item.get("alpha") is None else float(t_item["alpha"])
                for ds in datasets:
                    for method in p2["main_methods"]:
                        for seed in seeds:
                            jobs.append(
                                P2Job(
                                    block="main",
                                    variant_name=str(method),
                                    track=trk,
                                    alpha=alpha,
                                    dataset=ds,
                                    method=str(method),
                                    seed=seed,
                                    radio_speed=main_radio,
                                    csi_sigma=sigma,
                                    csi_backoff=backoff,
                                    lambda_rd=lam if method == "heterocomp" else 0.0,
                                )
                            )
        elif blk == "alpha05":
            for ds in datasets:
                for method in p2["alpha05_methods"]:
                    for seed in seeds:
                        jobs.append(
                            P2Job(
                                block="alpha05",
                                variant_name=str(method),
                                track="track_b",
                                alpha=0.5,
                                dataset=ds,
                                method=str(method),
                                seed=seed,
                                radio_speed=main_radio,
                                csi_sigma=sigma,
                                csi_backoff=backoff,
                                lambda_rd=lam if method == "heterocomp" else 0.0,
                            )
                        )
        elif blk == "rc_non_iid":
            for ds in datasets:
                for method in p2["rc_non_iid_methods"]:
                    for seed in seeds:
                        jobs.append(
                            P2Job(
                                block="rc_non_iid",
                                variant_name=str(method),
                                track="rc_non_iid",
                                alpha=0.1,
                                dataset=ds,
                                method=str(method),
                                seed=seed,
                                radio_speed=main_radio,
                                csi_sigma=sigma,
                                csi_backoff=backoff,
                                lambda_rd=lam if method == "heterocomp" else 0.0,
                            )
                        )
        elif blk == "radios":
            for r_speed in extra_radios:
                for ds in datasets:
                    for method in p2["radio_methods"]:
                        for seed in seeds:
                            jobs.append(
                                P2Job(
                                    block="radios",
                                    variant_name=str(method),
                                    track="track_b",
                                    alpha=0.1,
                                    dataset=ds,
                                    method=str(method),
                                    seed=seed,
                                    radio_speed=r_speed,
                                    csi_sigma=sigma,
                                    csi_backoff=backoff,
                                    lambda_rd=lam if method == "heterocomp" else 0.0,
                                )
                            )
        elif blk == "ablations":
            for var in p2["ablation_variants"]:
                v_name = str(var["name"])
                v_method = str(var.get("method", "heterocomp"))
                for ds in datasets:
                    for seed in ab_seeds:
                        jobs.append(
                            P2Job(
                                block="ablations",
                                variant_name=v_name,
                                track="track_b",
                                alpha=0.1,
                                dataset=ds,
                                method=v_method,
                                seed=seed,
                                radio_speed=main_radio,
                                csi_sigma=sigma,
                                csi_backoff=backoff,
                                lambda_rd=float(var.get("lambda_rd", lam)),
                                residual_staleness_decay=float(
                                    var.get("residual_staleness_decay", 0.9)
                                ),
                                delta_min=float(var.get("delta_min", 0.05)),
                                disable_error_feedback=bool(
                                    var.get("disable_error_feedback", False)
                                ),
                            )
                        )
        elif blk == "int8_dl":
            for ds in datasets:
                for method in p2["int8_dl_methods"]:
                    for seed in ab_seeds:
                        jobs.append(
                            P2Job(
                                block="int8_dl",
                                variant_name=f"{method}_int8dl",
                                track="track_b",
                                alpha=0.1,
                                dataset=ds,
                                method=str(method),
                                seed=seed,
                                radio_speed=main_radio,
                                csi_sigma=sigma,
                                csi_backoff=backoff,
                                lambda_rd=lam if method == "heterocomp" else 0.0,
                                downlink_int8=True,
                            )
                        )
        elif blk == "audit_controls":
            ac = p2.get("audit_controls") or {}
            screened_method = str(ac.get("screened_variant", "stc_capped_gr_02_screened"))
            screened_radios = [
                str(r)
                for r in ac.get("screened_radio_speeds", ["50kbps_extreme", "100kbps_tight"])
            ]
            screened_seeds = [int(s) for s in ac.get("screened_seeds", seeds)]
            for r_speed in screened_radios:
                for ds in datasets:
                    for seed in screened_seeds:
                        jobs.append(
                            P2Job(
                                block="audit_controls",
                                variant_name=screened_method,
                                track="track_b",
                                alpha=0.1,
                                dataset=ds,
                                method=screened_method,
                                seed=seed,
                                radio_speed=r_speed,
                                csi_sigma=sigma,
                                csi_backoff=backoff,
                                lambda_rd=0.0,
                            )
                        )
            clipped_method = str(ac.get("clipped_variant", "heterocomp_clipped_2b"))
            clipped_radio = str(ac.get("clipped_radio_speed", main_radio))
            clipped_seeds = [int(s) for s in ac.get("clipped_seeds", ab_seeds)]
            for ds in datasets:
                for seed in clipped_seeds:
                    jobs.append(
                        P2Job(
                            block="audit_controls",
                            variant_name=clipped_method,
                            track="track_b",
                            alpha=0.1,
                            dataset=ds,
                            method=clipped_method,
                            seed=seed,
                            radio_speed=clipped_radio,
                            csi_sigma=sigma,
                            csi_backoff=backoff,
                            lambda_rd=lam,
                        )
                    )
        elif blk == "audit_clipped_2b":
            ac = p2.get("audit_controls") or {}
            clipped_method = str(ac.get("clipped_variant", "heterocomp_clipped_2b"))
            clipped_radio = str(ac.get("clipped_radio_speed", main_radio))
            clipped_seeds = [int(s) for s in ac.get("clipped_seeds", ab_seeds)]
            for ds in datasets:
                for seed in clipped_seeds:
                    jobs.append(
                        P2Job(
                            block="audit_controls",
                            variant_name=clipped_method,
                            track="track_b",
                            alpha=0.1,
                            dataset=ds,
                            method=clipped_method,
                            seed=seed,
                            radio_speed=clipped_radio,
                            csi_sigma=sigma,
                            csi_backoff=backoff,
                            lambda_rd=lam,
                        )
                    )
    return jobs


def freeze_p2_val_anchors(cfg: dict[str, Any], *, allow_partial: bool = False) -> dict[str, Any]:
    """Compute per-seed and stratum-mean validation targets from completed ``fedavg_ref`` runs."""
    p2 = validate_p2_config(cfg)
    run_root = Path(cfg["paths"]["run_root"])
    rules = p2.get("target_rules", {})
    ref_win = int(p2.get("anchor_ref_window_rounds", 10))
    edge_off = float(rules.get("edge_iiot_offset", 0.02))
    other_off = float(rules.get("other_offset", 0.01))

    jobs = _anchor_job_list(cfg)
    grouped: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for job in jobs:
        rdir = job.run_dir(run_root)
        sfile = rdir / "summary.json"
        rmfile = rdir / "round_metrics.jsonl"
        if not sfile.is_file() or not rmfile.is_file():
            missing.append(str(rdir))
            continue
        summary = json.loads(sfile.read_text(encoding="utf-8"))
        if summary.get("final_test_score") is not None:
            raise ValueError(f"Anchor run {rdir} leaked Test evaluation!")
        rows = [json.loads(ln) for ln in rmfile.read_text(encoding="utf-8").splitlines() if ln]
        res = compute_target_from_ref(
            rows,
            dataset=job.dataset,
            ref_window_rounds=ref_win,
            edge_iiot_offset=edge_off,
            other_offset=other_off,
        )
        if res is None:
            missing.append(str(rdir))
            continue
        a_ref, tau = res
        key = _anchor_stratum_key(job.track, job.alpha, job.dataset)
        grouped.setdefault(key, []).append(
            {
                "seed": job.seed,
                "a_ref_val": a_ref,
                "tau": tau,
                "final_val_score": float(summary["final_val_score"]),
            }
        )

    if missing and not allow_partial:
        raise FileNotFoundError(
            f"Cannot freeze P2 validation anchors: {len(missing)} runs missing (first: {missing[0]})"
        )

    anchors: dict[str, dict[str, Any]] = {}
    for key, entries in sorted(grouped.items()):
        by_seed = {str(e["seed"]): e for e in entries}
        mean_tau = sum(float(e["tau"]) for e in entries) / len(entries)
        mean_ref = sum(float(e["a_ref_val"]) for e in entries) / len(entries)
        anchors[key] = {
            "mean_a_ref_val": mean_ref,
            "mean_tau": mean_tau,
            "by_seed": by_seed,
        }

    payload = {
        "schema_version": P2_ANCHORS_SCHEMA,
        "validation_only": True,
        "outer_split_seed": 13,
        "protocol_sha256": protocol_sha256(cfg),
        "anchors": anchors,
    }
    out_path = run_root / "p2_val_anchors.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _job_cfg(
    base_cfg: dict[str, Any],
    job: P2Job,
    frozen_stc: dict[str, Any] | None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("data", {})["outer_split_seed"] = 13
    cfg.setdefault("deadlines", {})["enforce_energy_cap"] = True
    cfg.setdefault("federated", {})["server_rounds"] = int(base_cfg["p2_evidence"]["round_horizon"])
    cfg["csi"] = {
        "error_model": "gaussian_log_normal",
        "sigma": float(job.csi_sigma),
        "backoff_factor": float(job.csi_backoff),
        "uniform_error_frac": 0.0,
    }
    comp = cfg.setdefault("compression", {})
    comp["lambda_rd"] = float(job.lambda_rd)
    comp["residual_staleness_decay"] = float(job.residual_staleness_decay)
    comp["delta_min"] = float(job.delta_min)
    comp["disable_error_feedback"] = bool(job.disable_error_feedback)
    comp["downlink_int8"] = bool(job.downlink_int8)
    if frozen_stc is not None:
        by_ds = copy.deepcopy(frozen_stc.get("by_dataset_track", {}))
        # rc_non_iid inherits the track_b Validation-selected static stc_best_val arm.
        for ds_map in by_ds.values():
            if isinstance(ds_map, dict) and "track_b" in ds_map and "rc_non_iid" not in ds_map:
                ds_map["rc_non_iid"] = copy.deepcopy(ds_map["track_b"])
        comp["stc_best_val"] = by_ds
    return cfg


def _load_optional_target(run_root: Path, job: P2Job) -> float | None:
    anchor_file = run_root / "p2_val_anchors.json"
    if not anchor_file.is_file():
        repo_anchor = ROOT_DIR / "experiments" / "p2_val_anchors.json"
        anchor_file = repo_anchor if repo_anchor.is_file() else anchor_file
    if not anchor_file.is_file():
        return None
    data = json.loads(anchor_file.read_text(encoding="utf-8"))
    key = _anchor_stratum_key(job.track, job.alpha, job.dataset)
    entry = (data.get("anchors") or {}).get(key)
    if not isinstance(entry, dict):
        return None
    seed_entry = (entry.get("by_seed") or {}).get(str(job.seed))
    if isinstance(seed_entry, dict) and "tau" in seed_entry:
        return float(seed_entry["tau"])
    if "mean_tau" in entry:
        return float(entry["mean_tau"])
    return None


def _execute_p2_jobs(
    cfg: dict[str, Any],
    jobs: list[P2Job],
    *,
    frozen_stc: dict[str, Any] | None,
    num_shards: int,
    shard_index: int,
    download_public: bool,
    skip_missing_datasets: bool,
) -> dict[str, int]:
    sharded = shard_jobs(jobs, num_shards=num_shards, shard_index=shard_index)
    run_root = Path(cfg["paths"]["run_root"])
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[tuple[str, int], DatasetBundle | None] = {}
    executed = 0
    skipped = 0

    for job in sharded:
        run_dir = job.run_dir(run_root)
        if is_run_complete(run_dir):
            skipped += 1
            continue
        if not guard.has_budget():
            break
        b_key = (job.dataset, job.seed)
        if b_key not in bundle_cache:
            try:
                bundle_cache[b_key] = load_dataset_bundle(
                    job.dataset,
                    cfg,
                    seed=job.seed,
                    download=download_public and job.dataset != "edge_iiot",
                    outer_split_seed=13,
                )
            except FileNotFoundError:
                if skip_missing_datasets:
                    bundle_cache[b_key] = None
                else:
                    raise
        bundle = bundle_cache[b_key]
        if bundle is None:
            continue
        j_cfg = _job_cfg(cfg, job, frozen_stc)
        tau = None if job.skip_test_eval else _load_optional_target(run_root, job)
        summary = run_fl_experiment(
            cfg=j_cfg,
            bundle=bundle,
            track=job.track,
            method=job.method,
            seed=job.seed,
            run_dir=run_dir,
            alpha=job.alpha,
            radio_speed=job.radio_speed,
            target_score=tau,
            lambda_rd=job.lambda_rd,
            csi_error_model="gaussian_log_normal",
            csi_error_sigma=job.csi_sigma,
            csi_backoff_factor=job.csi_backoff,
            skip_test_eval=job.skip_test_eval,
        )
        executed += 1
        print(
            f"[{job.block}] {job.radio_speed}/{job.track}/{job.dataset}/{job.variant_name}/s{job.seed} -> "
            f"val_ema={summary['final_val_score']:.4f}, test={summary['final_test_score']}, "
            f"bytes={summary['total_sim_bytes']}",
            flush=True,
        )
    return {"total_shard": len(sharded), "executed": executed, "skipped_complete": skipped}


def _run_prep_val_sharded(
    cfg: dict[str, Any],
    *,
    num_shards: int,
    shard_index: int,
    download_public: bool,
    skip_missing_datasets: bool,
) -> dict[str, Any]:
    """Shard ``prep_val`` uniformly across both `fedavg_ref` anchors and `stc_best_val` grid."""
    anchor_jobs = _anchor_job_list(cfg)
    stc_jobs = build_stc_selector_jobs(cfg)
    combined: list[tuple[str, P2Job | StcGridJob]] = [("anchor", j) for j in anchor_jobs] + [
        ("stc", j) for j in stc_jobs
    ]
    sharded = shard_jobs(combined, num_shards=num_shards, shard_index=shard_index)
    a_shard = [j for kind, j in sharded if kind == "anchor" and isinstance(j, P2Job)]
    s_shard = [j for kind, j in sharded if kind == "stc" and isinstance(j, StcGridJob)]

    a_res = _execute_p2_jobs(
        cfg,
        a_shard,
        frozen_stc=None,
        num_shards=1,
        shard_index=0,
        download_public=download_public,
        skip_missing_datasets=skip_missing_datasets,
    )
    # Run the sharded stc_best_val slice directly.
    run_root = Path(cfg["paths"]["run_root"])
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[str, DatasetBundle | None] = {}
    s_exec = 0
    s_skip = 0
    for sjob in s_shard:
        rdir = sjob.run_dir(run_root)
        if is_run_complete(rdir):
            s_skip += 1
            continue
        if not guard.has_budget():
            break
        if sjob.dataset not in bundle_cache:
            try:
                bundle_cache[sjob.dataset] = load_dataset_bundle(
                    sjob.dataset,
                    cfg,
                    seed=sjob.seed,
                    download=download_public and sjob.dataset != "edge_iiot",
                    outer_split_seed=13,
                )
            except FileNotFoundError:
                if skip_missing_datasets:
                    bundle_cache[sjob.dataset] = None
                else:
                    raise
        bundle = bundle_cache[sjob.dataset]
        if bundle is None:
            continue
        j_cfg = copy.deepcopy(cfg)
        j_cfg.setdefault("compression", {}).setdefault("stc_best_val", {}).setdefault(
            sjob.dataset, {}
        )[sjob.track] = {"ratio": sjob.ratio, "bit_width": sjob.bit_width}
        summary = run_fl_experiment(
            cfg=j_cfg,
            bundle=bundle,
            track=sjob.track,
            method="stc_best_val",
            seed=sjob.seed,
            run_dir=rdir,
            alpha=sjob.alpha,
            radio_speed=sjob.radio_speed,
            lambda_rd=0.0,
            csi_error_model="gaussian_log_normal",
            csi_error_sigma=sjob.csi_sigma,
            csi_backoff_factor=sjob.csi_backoff,
            skip_test_eval=True,
        )
        s_exec += 1
        print(
            f"[stc_best_val] {sjob.dataset}/{sjob.track}/{sjob.arm_tag} -> "
            f"val_ema={summary['final_val_score']:.4f}, bytes={summary['total_sim_bytes']}",
            flush=True,
        )
    return {"anchors": a_res, "stc_selector": {"executed": s_exec, "skipped_complete": s_skip}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Protocol v7 P2 evidence blocks")
    parser.add_argument("--config", default=str(ROOT_DIR / "configs" / "p2_evidence.yaml"))
    parser.add_argument("--block", required=True, choices=VALID_BLOCKS)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--frozen-stc-path", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--skip-finalize", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--with-centralized-val", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.data_root:
        cfg["paths"]["data_root"] = str(args.data_root)
    if args.run_root:
        cfg["paths"]["run_root"] = str(args.run_root)
    p2 = validate_p2_config(cfg)
    frozen_stc_path = (
        Path(args.frozen_stc_path)
        if args.frozen_stc_path
        else ROOT_DIR / str(p2.get("frozen_stc_path", "experiments/stc_best_val_frozen.json"))
    )

    if args.block == "prep_val":
        if not args.finalize_only:
            res = _run_prep_val_sharded(
                cfg,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
                download_public=args.download_public,
                skip_missing_datasets=args.skip_missing_datasets,
            )
            print(f"[P2 prep_val] Summary: {res}", flush=True)
        if (not args.skip_finalize and args.num_shards == 1) or args.finalize_only:
            anchors = freeze_p2_val_anchors(cfg, allow_partial=args.skip_missing_datasets)
            frozen_stc = freeze_stc_best_val(
                cfg, output_path=frozen_stc_path, allow_partial=args.skip_missing_datasets
            )
            print(
                f"[P2 prep_val] Froze {len(anchors['anchors'])} anchor strata and "
                f"{len(frozen_stc['selected'])} stc_best_val strata -> {frozen_stc_path}",
                flush=True,
            )
            if args.with_centralized_val:
                cent = run_centralized_validation_check(cfg, datasets=tuple(p2["datasets"]), seed=13)
                cent_path = Path(cfg["paths"]["run_root"]) / "p2_centralized_val_ref.json"
                cent_path.write_text(json.dumps(cent, indent=2), encoding="utf-8")
                print(f"[P2 prep_val] Centralized Val refs saved -> {cent_path}", flush=True)
        return

    frozen_stc = load_frozen_stc_best_val(frozen_stc_path, [str(d) for d in p2["datasets"]])
    jobs = build_p2_jobs(cfg, args.block)
    res = _execute_p2_jobs(
        cfg,
        jobs,
        frozen_stc=frozen_stc,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        download_public=args.download_public,
        skip_missing_datasets=args.skip_missing_datasets,
    )
    print(f"[P2 {args.block}] Summary: {res}", flush=True)


if __name__ == "__main__":
    main()
