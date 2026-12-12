"""Published model-selection rules used in both the README and the supervisor report."""

from typing import NamedTuple


class PaperSelection(NamedTuple):
    model: str
    datasets: str
    selection: str
    comparison: str
    sources: dict[str, str]


PENG = "https://github.com/13927/srl-battery-soh/blob/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b"
LIU = "https://github.com/USTC-AI4EEE/PIKAN/blob/c8087c41e2a31831f9f6518fb03858c38e711bee"
WANG = "https://github.com/wang-fujin/PINN4SOH/blob/cc3cc5053caf38f04e0665f7f88cb109144d035e"
ZHAO = "https://github.com/USTC-AI4EEE/PGKAN/blob/ab77ef14edc4b0c4cafa65771b834950a4292fb4"
YOHANNES = "https://github.com/zackjohan/IAW-PI-EKAN-for-SOH/blob/40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa"

SELECTION = {
    "Peng": PaperSelection(
        "GBDT, Ridge and TabPFN",
        "XJTU (2C, 3C, R2.5, R3, RW, satellite), TJU (1–3), MIT, HUST.",
        "The study fixed eight model and feature combinations and trained them on development cells. "
        "Pipeline B also fitted scaling on those cells. Table 10 does not select a winner on a separate "
        "validation set.",
        "For each configuration, the authors averaged per-cell test RMSE and took the median of five runs. "
        "Table 10 highlights the lowest of eight test scores per group, e.g. history-based GBDT at 0.830 pp "
        "on XJTU-2C and raw-feature TabPFN at 0.780 pp on XJTU-3C. ReCharge selects weights on validation "
        "data.",
        {
            "Table 10": "https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010",
            "Training and test": PENG + "/experiments/bexp50_linear_baseline.py#L126-L155",
            "GBDT and Ridge": PENG + "/experiments/bexp56_strict_rerun.py#L59-L64",
            "TabPFN": PENG + "/experiments/bexp60_strict_tabpfn_cpu.py#L13-L24",
        },
    ),
    "Liu": PaperSelection(
        "PIKAN",
        "XJTU B1–B6, TJU B1–B3, MIT, HUST.",
        "PIKAN_opt checkpoints when validation MSE improves. In all four dataset scripts, the outer search "
        "tests each pair of loss weights α and β and retains the pair with the lowest test MAPE.",
        "The published XJTU loop runs only B6 (satellite), which leaves the other batches undocumented in "
        "that version. Repository Table 7.1 reports individual variants. Dashes indicate unverified journal "
        "scores.",
        {
            "PIKAN_opt": LIU + "/Model/PIKAN_opt.py#L224-L249",
            "XJTU": LIU + "/main_our_models_optimize_XJTU.py#L104-L154",
            "TJU": LIU + "/main_our_models_optimize_TJU.py#L198-L209",
            "MIT": LIU + "/main_our_models_optimize_MIT.py#L121-L134",
            "HUST": LIU + "/main_our_models_optimize_HUST.py#L122-L135",
            "Repository Table 7.1": LIU + "/README.md#71-results-of-regular-experiments-on-four-datasets",
        },
    ),
    "Wang": PaperSelection(
        "PINN4SOH",
        "XJTU B1–B6, TJU B1–B3, MIT, HUST.",
        "Supplementary Note 3 describes a search over depth, width, α and β without specifying the selection "
        "split. The article reports a roughly 6:2:2 cell split. The code holds out whole test cells and "
        "randomly splits adjacent-cycle pairs from development cells 80/20.",
        "A lower validation MSE triggers checkpointing and test evaluation. Archived predictions reproduce "
        "Table 2 for ten offline groups. MIT differs from Supplementary Table S6. Online comparisons use the "
        "published scores for context.",
        {
            "Methods": "https://www.nature.com/articles/s41467-024-48779-z",
            "Architecture search, Note 3": "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-48779-z/MediaObjects/41467_2024_48779_MOESM1_ESM.pdf#page=14",
            "XJTU split": WANG + "/main_XJTU.py#L11-L27",
            "Loader": WANG + "/dataloader/dataloader.py#L149-L174",
            "Epoch selection": WANG + "/Model/Model.py#L277-L314",
            "Table 2": "https://www.nature.com/articles/s41467-024-48779-z/tables/2",
        },
    ),
    "Zhao": PaperSelection(
        "PGKAN",
        "XJTU and TJU with batches pooled within each dataset, MIT, HUST.",
        "The supplement reports validation-based tuning and stopping. The code holds out test cells, splits "
        "development pairs randomly 80/20 and sets hyperparameters per dataset. It logs test scores when "
        "validation MSE improves.",
        "We could not verify absolute RMSE and MAPE pairs for these four groups. On TJU, the supplement "
        "lists 105 development and 25 test cells. The code and our refit use 104 and 26. The difference is "
        "in batch 3. Counts agree elsewhere.",
        {
            "Supplementary Table I": "https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf",
            "TJU split": ZHAO + "/train_pgkan_pde.py#L291-L315",
            "Epoch selection": ZHAO + "/Model/PGKAN.py#L679-L701",
        },
    ),
    "Yohannes": PaperSelection(
        "IAW-PI-EKAN",
        "XJTU/NCM, TJU/NCA, TJU/NCM_NCA, CALCE/LCO, SNL/LFP, HNEI (NCM_LCO in code), Stanford/NCA, NA-ion.",
        "The main experiment fixes the PI-EKAN architecture and assigns distinct cells to training, "
        "validation and testing. A relative improvement in validation MSE above 0.1% triggers checkpointing "
        "and test evaluation. The optional random search covers baseline models.",
        "Table S4 averages ten test errors per dataset using current-charge features. XJTU gives 0.7148 pp "
        "RMSE and 0.5942% MAPE. Both online variants use different preprocessing, so S4 serves as a "
        "reference.",
        {
            "Network configuration": YOHANNES + "/main_pi_ekan.py#L5-L43",
            "Epoch selection and test": YOHANNES + "/util/training.py#L257-L328",
            "Baseline search": YOHANNES + "/main_baseline.py#L17-L39",
            "Tables S1 and S4": "https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx",
        },
    ),
}
