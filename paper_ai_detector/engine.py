"""Two inference scales over the frozen CPU networks. All reported spans are inclusive, one-based."""
from functools import lru_cache
import csv
import hashlib
import json
import math
from itertools import groupby

import numpy as np
import torch

from . import ARTIFACTS
from . import homoglyph_guard
from .ingest import Manuscript, Section, from_text, read_document
from artifacts import v22_router_and_cusum as router
from artifacts.prose_shield import rhythm_features as rf
from artifacts.prose_shield.documents import role
from artifacts.prose_shield.dual_scale import scalar_logits, sequence_inputs
from artifacts.prose_shield.model_runtime import ADVICE, _dual_scores, _restore, _sequence_model
from artifacts.prose_shield.network import ProseShieldHardenedNet
from artifacts.human_cadence.corridors import distance

PRESETS = {"floor": (6, 2), "fine": (10, 3), "min_reliable": (16, 4), "section": (24, 6)}
DOMAINS = ("EcoEnv", "BioMed", "PhysEng", "CompAI", "EarthHydro", "EconSoc")
HIGH, ELEVATED, HUMAN, SHORT = "HIGH_RISK_1PCT", "ELEVATED_RISK_5PCT", "HUMAN_CONSISTENT", "INSUFFICIENT_LENGTH"


def length_bin(n):
    if n < 4:
        return None
    return "4-15" if n < 16 else "16-31" if n < 32 else "32-63" if n < 64 else "64-9999"


def tier(p, high, elevated):
    return HIGH if p > high else ELEVATED if p > elevated else HUMAN


def verify_artifacts():
    manifest = json.loads((ARTIFACTS / "ARTIFACTS_SHA256.json").read_text("utf8"))
    required = {"prose_shield_production_artifact.pt", "prose_shield_v21_tcn_block_attn.pt",
                "prose_shield_v22_router.json", "domain_6_calibration.json"}
    if not required.issubset(manifest):
        raise ValueError("Incomplete artifact manifest")
    for name, digest in manifest.items():
        if hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Artifact checksum mismatch for {name}")


def page_features(rows, domain):
    section = Section("Introduction", [r.text for r in rows])
    return rf.extract(Manuscript("Window", [section]).schema(domain))


def tensor_inputs(seq, mask):
    return torch.from_numpy(seq[None]), torch.from_numpy(mask[None])


def full_inputs(values):
    seq = np.zeros((12, max(160, len(values))), dtype=np.float32)
    seq[:, :len(values)] = values.T
    return tensor_inputs(seq, np.arange(seq.shape[1]) < len(values))


def check_options(mode, width, stride):
    if mode not in PRESETS:
        raise ValueError("Unknown window preset")
    w, s = PRESETS[mode]
    w = w if width is None else width
    s = min(s, w) if stride is None else stride
    if type(w) is not int or w < 4:
        raise ValueError("Window size must be an integer of at least 4")
    if type(s) is not int or not 1 <= s <= w:
        raise ValueError("Stride must be an integer from 1 through the window size")
    return w, s


class Detector:
    def __init__(self):
        verify_artifacts()
        torch.set_num_threads(1)
        self.params = router.load_parameters(ARTIFACTS / "prose_shield_v22_router.json")
        self.audited_auc = {}
        with (ARTIFACTS / "table_v22_nyquist_upsampling_ablation.csv").open(encoding="utf8",newline="") as curve:
            for row in csv.DictReader(curve):
                if (row["metric"] == "v22_auc" and row["fold"] == "pooled" and
                        row["subset"] == "all_capped" and row["cap"].isdigit() and row["source"] in ("7B","Wild")):
                    cohort = "paired_auc" if row["source"]=="7B" else "wild_auc"
                    self.audited_auc.setdefault(int(row["cap"]), {})[cohort] = float(row["value"])
        self.calibration = json.loads((ARTIFACTS / "domain_6_calibration.json").read_text("utf8"))
        self.bundle = torch.load(ARTIFACTS / "prose_shield_v21_tcn_block_attn.pt", weights_only=True, map_location="cpu")
        states = torch.load(ARTIFACTS / "prose_shield_production_artifact.pt", weights_only=True, map_location="cpu")
        self.endpoint = _restore(ProseShieldHardenedNet(False), states["endpoint"])
        self.wild_component = self.bundle["wild_seq_es"]
        self.wild = _sequence_model(self.wild_component)
        self.uniform = _sequence_model(self.bundle["uniform_deconf_seq"])
        self.stack = self.bundle["stack_3comp"]
        self.matched = _restore(ProseShieldHardenedNet(True), self.stack["matched_state_dict"])

    def thresholds(self, n):
        return router.cutoff(n, self.params, 1), router.cutoff(n, self.params, 5)

    def routed(self, n, seq, wild_logit, stack_prob):
        scalar = 0.
        if n < 72:
            features = router.prefix_scalar_features(seq, n)
            scalar = scalar_logits(self.stack["scalar_forest"], [features]).item()
        stack_logit = math.log(stack_prob) - math.log1p(-stack_prob) if 24 < n < 72 else 0.
        return router.route_probability(n, wild_logit, scalar, stack_logit, stack_prob, self.params)

    @torch.no_grad()
    def score(self, features):
        n = features.metrics["n_narrative_sentences"]
        x, mask = tensor_inputs(features.seq, features.mask)
        inputs = sequence_inputs(x, mask, self.wild_component)
        wild, _, stack = _dual_scores(features, inputs, self.bundle, self.wild, self.uniform, self.matched)
        p = self.routed(n, features.seq, self.wild(*inputs).item(), stack)
        high, elevated = self.thresholds(n)
        return dict(status="OK", n_sents=n, routed_ai_prob=p, risk_tier=tier(p, high, elevated),
                    threshold_1pct_fpr=high, threshold_5pct_fpr=elevated, length_bin=length_bin(n),
                    route_regime="short_model [4-24]" if n <= 24 else "linear_blend [25-71]" if n < 72 else "full_stack [>=72]",
                    dual_scale_wild_prob=wild, dual_scale_stack_prob=stack,
                    estimated_llm_mixture_eta=self.endpoint(x, mask).sigmoid().item())

    @torch.no_grad()
    def window_score(self, rows, descriptions, domain):
        n = len(rows)
        if n > 24:
            return self.score(page_features(rows, domain))["routed_ai_prob"]
        values = rf.channels(descriptions, np.linspace(0, 1, n))
        x, mask = full_inputs(values)
        wild_logit = self.wild(*sequence_inputs(x, mask, self.wild_component)).item()
        return self.routed(n, x[0].numpy(), wild_logit, 0.)

    def localize(self, rows, descriptions, domain, mode, width, stride):
        n = len(rows)
        w = min(width, n)
        results = [dict(r._asdict(), peak_ai_prob=None, mean_ai_prob=None, risk_tier=SHORT,
                        structural_driver=None, covering_windows=0) for r in rows]
        out = dict(window_mode=mode, requested_window_sents=width, window_sents=w, stride=stride,
                   length_bin=length_bin(w), audited_prefix_auc=self.audited_auc.get(w), sentences=results, windows=[], segments=[],
                   threshold_1pct_fpr=None, threshold_5pct_fpr=None,
                   ai_flagged_sentence_rate_1pct=None, ai_flagged_sentence_rate_5pct=None)
        if w < 4:
            return out
        high, elevated = self.thresholds(w)
        out.update(threshold_1pct_fpr=high, threshold_5pct_fpr=elevated)
        starts = list(range(0, n-w+1, stride))
        if starts[-1] != n-w:
            starts.append(n-w)
        sums = np.zeros(n)
        for i in starts:
            block = descriptions[i:i+w]
            p = self.window_score(rows[i:i+w], block, domain)
            lengths = [d.words for d in block]
            driver = f"Median {np.median(lengths):g} words per sentence; {sum(20 <= v <= 32 for v in lengths)}/{w} sentences have 20–32 words."
            flag = tier(p, high, elevated)
            out["windows"].append(dict(sent_start=i+1, sent_end=i+w, routed_ai_prob=p, risk_tier=flag,
                                       length_bin=out["length_bin"], threshold_1pct_fpr=high,
                                       threshold_5pct_fpr=elevated, structural_driver=driver))
            sums[i:i+w] += p
            for r in results[i:i+w]:
                r["covering_windows"] += 1
                if r["peak_ai_prob"] is None or p > r["peak_ai_prob"]:
                    r.update(peak_ai_prob=p, structural_driver=driver, risk_tier=flag)
        for r, total in zip(results, sums):
            r["mean_ai_prob"] = float(total / r["covering_windows"])
        out["ai_flagged_sentence_rate_1pct"] = sum(r["risk_tier"] == HIGH for r in results)/n
        out["ai_flagged_sentence_rate_5pct"] = sum(r["risk_tier"] != HUMAN for r in results)/n
        for flagged, run in groupby(range(n), lambda j: results[j]["risk_tier"] != HUMAN):
            if not flagged:
                continue
            ix = list(run)
            first, last = ix[0], ix[-1]
            part = rows[first:last+1]
            probs = [results[j]["peak_ai_prob"] for j in ix]
            best = ix[int(np.argmax(probs))]
            out["segments"].append(dict(segment_id=len(out["segments"])+1, sent_start=first+1, sent_end=last+1,
                n_sentences=len(ix), n_words=sum(d.words for d in descriptions[first:last+1]),
                sections=list(dict.fromkeys(r.section for r in part)),
                paragraph_range=[part[0].paragraph_idx, part[-1].paragraph_idx], peak_ai_prob=max(probs),
                mean_ai_prob=float(np.mean(probs)), margin_over_1pct=max(probs)-high, risk_tier=tier(max(probs),high,elevated),
                structural_drivers=[results[best]["structural_driver"]], excerpt=" ".join(r.text for r in part)))
        return out

    def diagnostics(self, rows, descriptions, groups):
        if len(rows) < 4:
            return None, []
        positions = np.concatenate([np.linspace(0, 1, len(g)) for _, g in groups if g])
        x, mask, weights = sequence_inputs(*full_inputs(rf.channels(descriptions, positions)), self.wild_component)
        with torch.no_grad():
            states = self.wild.sentence_states(x, mask)
            blocks = self.wild.block_representations(states, weights)[0]
            deltas = blocks.diff(dim=0).abs().sum(-1).tolist()
            splits = router.localize(states[0, :, :len(rows)].T.tolist(), deltas)
        switches = {}
        for method, fraction in splits.items():
            left = max(1, min(len(rows)-1, round(fraction*len(rows))))
            switches[method] = dict(normalized_location=fraction, after_sentence=left,
                                    before_text=rows[left-1].text, after_text=rows[left].text)
        switches["delta_l1"] = deltas
        # Midpoint IG of the wild structural logit, baseline at standardized zero.
        total = torch.zeros_like(x[0])
        batch = max(1, min(32, 12000 // x.shape[-1]))
        for i in range(0, 32, batch):
            alpha = (torch.arange(i, min(32, i+batch))[:, None, None]+.5)/32
            scaled = (alpha*x).requires_grad_()
            grad, = torch.autograd.grad(self.wild(scaled, mask.expand(len(alpha), -1),
                                        weights.expand(len(alpha), -1, -1)).sum(), scaled)
            total += grad.sum(0).detach()
        ig = (total*x[0]/32).T[:len(rows)].numpy()
        magnitudes = np.abs(ig).sum(axis=1)
        top = []
        for j in np.argsort(-magnitudes, kind="stable")[:5]:
            channel = int(np.abs(ig[j]).argmax())
            top.append(dict(rows[j]._asdict(), magnitude=float(magnitudes[j]), attribution=ig[j].tolist(),
                            dominant_channel=rf.CHANNELS[channel], explanation=ADVICE[channel]))
        return switches, top

    def scan(self, paper, discipline="CompAI", window_mode="min_reliable", window_sents=None, stride=None):
        w, s = check_options(window_mode, window_sents, stride)
        if discipline not in DOMAINS:
            raise ValueError("Unknown discipline")
        groups = paper.groups()
        rows = [r for _, g in groups for r in g]
        descriptions = [rf.describe(r.text) for r in rows]
        n = sum(len(g) for sec, g in groups if role(sec.name) in rf.NARRATIVE)
        audit = homoglyph_guard.audit("\n".join(p for sec in paper.sections for p in sec.paragraphs))
        rhythm = dict.fromkeys(("sent_len_iqr", "medium_20_32_share", "monotone_run3_rate",
                                "paragraph_dag_sink_grounding", "hollow_ending_rate", "mahalanobis_distance_from_flagship"))
        if n >= 4:
            f = rf.extract(paper.schema(discipline))
            doc = self.score(f)
            rhythm.update(sent_len_iqr=float(f.metrics["sent_len_iqr"]), medium_20_32_share=float(f.metrics["mid_bloat_20_32_share"]),
                          mahalanobis_distance_from_flagship=distance(f.metrics, self.calibration["domains"][discipline]))
        else:
            doc = dict.fromkeys(("routed_ai_prob", "threshold_1pct_fpr", "threshold_5pct_fpr", "length_bin",
                                 "route_regime", "dual_scale_wild_prob", "dual_scale_stack_prob", "estimated_llm_mixture_eta"))
            doc.update(status=SHORT, risk_tier=SHORT, n_sents=n)
        rhythm.update(paragraph_metrics(rows, descriptions))
        doc.update(rhythm_profile=rhythm, homoglyph_audit=audit)
        localization = self.localize(rows, descriptions, discipline, window_mode, w, s)
        sections = []
        for sec, group in groups:
            score = self.score(page_features(group, discipline)) if len(group)>=4 else dict(status="TOO_SHORT", routed_ai_prob=None, risk_tier="TOO_SHORT")
            sections.append(dict(score, section=sec.name, n_sents=len(group),
                                 sent_start=group[0].sentence_idx if group else None, sent_end=group[-1].sentence_idx if group else None))
        switches, ig = self.diagnostics(rows, descriptions, groups)
        localization.update(section_scores=sections, switch_points=switches, integrated_gradients_top5=ig)
        return dict(source=paper.name, discipline=discipline, model="ProseShield v2.2", n_sentences=len(rows),
                    document_level=doc, segment_localization=localization)


def paragraph_metrics(rows, descriptions):
    triples = runs = 0
    grounding, hollow = [], []
    for _, indices in groupby(range(len(rows)), lambda i: rows[i].paragraph_idx):
        ix = list(indices)
        flags = [20 <= descriptions[i].words <= 32 for i in ix]
        runs += sum(all(flags[j:j+3]) for j in range(len(ix)-2))
        triples += max(0,len(ix)-2)
        if len(ix) >= 2:
            # Directed earlier-to-later shared content terms. Terminal indegree is scaled by possible predecessors.
            def terms(i):
                return {w for w in rf.WORD.findall(rows[i].text.casefold()) if len(w)>2 and w not in rf.CLOSED}
            sink = terms(ix[-1])
            incoming = sum(bool(terms(i) & sink) for i in ix[:-1])
            grounding.append(incoming/(len(ix)-1))
            hollow.append(incoming == 0 and descriptions[ix[-1]].clusters == 0)
    return dict(monotone_run3_rate=runs/triples if triples else None,
                paragraph_dag_sink_grounding=float(np.mean(grounding)) if grounding else None,
                hollow_ending_rate=float(np.mean(hollow)) if hollow else None)


@lru_cache(maxsize=1)
def default_detector():
    return Detector()


def scan(paper, **options):
    return default_detector().scan(paper, **options)

