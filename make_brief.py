"""Generate a self-contained brief from the recorded aggregate metrics."""
import csv,json,html,statistics
from pathlib import Path
r=json.loads(Path("results/report.json").read_text())
s=r["summary"]; get=lambda frac,name:next(x for x in s if x["label_fraction"]==frac and x["method"]==name)
j25=get(.25,"JEPA frozen + ridge");j100=get(1.0,"JEPA frozen + ridge")
b25=min((x for x in s if x["label_fraction"]==.25 and not x["method"].startswith("JEPA")),key=lambda x:x["mean_seed_rmse"])
b100=min((x for x in s if x["label_fraction"]==1 and not x["method"].startswith("JEPA")),key=lambda x:x["mean_seed_rmse"])
rnd=get(.25,"Random frozen + ridge")
rank=statistics.mean(h[-1]["effective_rank"] for h in r["history"].values())
test_n=r["dataset"]["split_sizes"]["test"]
table="| Model | 25% labels RMSE (mean ± SD) | 100% labels RMSE (mean ± SD) |\n|---|---:|---:|\n"
names=["JEPA frozen + ridge","Random frozen + ridge","Supervised same encoder","Fingerprint + descriptor RF","Descriptor ridge"]
for n in names:
    a,b=get(.25,n),get(1,n)
    table+=f"| {n} | {a['mean_seed_rmse']:.3f} ± {a['sd_seed_rmse']:.3f} | {b['mean_seed_rmse']:.3f} ± {b['sd_seed_rmse']:.3f} |\n"
direction25="lower" if j25["mean_seed_rmse"]<b25["mean_seed_rmse"] else "higher"
direction100="lower" if j100["mean_seed_rmse"]<b100["mean_seed_rmse"] else "higher"
rnddir="improved on" if j25["mean_seed_rmse"]<rnd["mean_seed_rmse"] else "did not improve on"
conclusion=f"At 25% labels, the JEPA-style model {rnddir} the random frozen encoder and its error was {direction25} than the best non-JEPA comparator ({b25['method']}). At 100% labels its error was {direction100} than {b100['method']}. These comparisons are descriptive on one fixed split, not statistically independent replications."
md=f"""# Can masked molecular representations help with small-label prediction?

**Mini molecular JEPA study — preliminary, December 2026.**

**Problem.** Measuring drug-relevant chemical properties is a laboratory activity; a model that learns transferable structure representations from unlabeled molecules could reduce the number of labels needed. A harder question is whether the model recognizes unfamiliar chemistry where its estimates are unreliable.

**Experiment.** A small CPU-only predictor learns latents from complementary masked molecular fingerprints, rather than reproducing the missing raw features. Its 24-dimensional embedding is compared to simple ML and neural controls on measured aqueous solubility (Delaney ESOL). Canonicalization produced {r['dataset']['canonical_n']} unique structures from {r['dataset']['raw_n']} rows; chemically scaffold-disjoint train/calibration/test counts were {r['dataset']['split_sizes']['train']}/{r['dataset']['split_sizes']['calibration']}/{test_n}. Five seeds; labels drawn from 25% and 100% of training molecules; no test structures in pretraining. Models were trained before evaluation using predefined configuration. No external APIs.

**Results** (RMSE in log mol/L; lower is better):

{table}
{conclusion}

The learned 24-dimensional embedding had mean effective covariance rank {rank:.2f}; this is a warning of low representational diversity despite the variance regularizer. The nominal 90% calibration-based ensemble intervals covered {j25['coverage']:.1%} of the {test_n} held-out molecules at 25% labels, with width {j25['interval_width']:.2f} log units. That observed result does not establish calibrated confidence under chemical distribution shift.

**Scientific significance.** This is a negative educational baseline for understanding where latent predictive learning is worth investing in, not a new drug discovery algorithm. Prior art already exists: [M-JEPA](https://arxiv.org/abs/2610.25163) uses molecular graph substructure masking; [Mol-JEPA](https://github.com/Boehringer-Ingelheim/mol-jepa) learns multimodal representations. Our teaching model is smaller and not a reproduction or comparison to either.

**Next research question for a domain expert:** For the types of chemical experiments they actually perform, can a graph-based JEPA with better representation diversity reduce labeling needs and improve reliability relative to chemistry-aware baselines when the test scaffolds are unfamiliar? Which prediction thresholds would be meaningful for experimental triage? Future work needs independent datasets, stronger graph representations, validated splits and scientific partners, with model/config selection done before opening a new holdout.

**Limitations.** Single small dataset and scaffold split; fingerprints lose graph geometry; no clinical conclusion, no toxicity or efficacy prediction, no claim of drug-discovery acceleration; no independently verified data redistribution permission; no comparison to pretrained Mol-JEPA; neural baselines and descriptor baselines have different input/compute budgets. Real lab prioritization would require scientific validation.

**Measured compute.** Run wall time {r['wall_seconds']:.1f} seconds including training, featurization and aggregate scoring on CPU (imports excluded); mean JEPA pretraining time per seed {j25['mean_pretrain_s']:.1f} seconds. No GPU, no API cost (cloud CPU runtime not costed).

[Delaney ESOL paper](https://doi.org/10.1021/ci034243x) · [MoleculeNet](https://arxiv.org/abs/1703.00564)
"""
Path("RESEARCH-BRIEF.md").write_text(md)
# Static report graph, no chart dependency.
colors=["#3167ad","#09a184"]; maxval=max(v["mean_seed_rmse"]+v["sd_seed_rmse"] for v in s)*1.1
bars=[]
for i,n in enumerate(names):
    y=44+i*62
    bars.append(f'<text x="0" y="{y+20}" font-size="13" fill="#172b4d">{html.escape(n)}</text>')
    for ii,f in enumerate([.25,1.]):
        a=get(f,n);xp=220;w=a["mean_seed_rmse"]/maxval*455;de=a["sd_seed_rmse"]/maxval*455
        yy=y+ii*23
        bars.append(f'<rect x="{xp}" y="{yy}" width="{w:.2f}" height="18" rx="3" fill="{colors[ii]}"/><line x1="{xp+w-de:.2f}" y1="{yy+9}" x2="{xp+w+de:.2f}" y2="{yy+9}" stroke="#172b4d" stroke-width="2"/><text x="{xp+w+de+5:.1f}" y="{yy+13}" fill="#172b4d" font-size="12">{a["mean_seed_rmse"]:.3f}</text>')
chart='<svg viewBox="0 0 760 380" role="img" aria-label="RMSE comparison of the five models"><text x="0" y="20" font-size="15" fill="#172b4d">Test RMSE (lower is better; bars show seed SD)</text>'+''.join(bars)+'<rect x="220" y="355" width="22" height="13" fill="#3167ad"/><text x="250" y="366" font-size="13">25% labels</text><rect x="380" y="355" width="22" height="13" fill="#09a184"/><text x="410" y="366" font-size="13">100% labels</text></svg>'
paras=[]
for para in md.split('\n\n'):
    if para.startswith('|'):continue
    if para.startswith('# '):paras.append('<h1>'+html.escape(para[2:])+'</h1>')
    else: paras.append('<p>'+html.escape(para).replace('\n','<br>')+'</p>')
page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mini Molecular JEPA Study</title><style>body{font:16px/1.55 system-ui;color:#172b4d;background:#eff4f9;margin:0;padding:28px}main{max-width:980px;margin:auto;background:white;padding:35px;border-radius:16px}h1{font-size:32px;line-height:1.15}svg{width:100%;height:auto}p{margin:1rem 0} .caption{color:#596b7c;font-size:14px}</style></head><body><main><h1>Mini molecular JEPA: can it help with fewer labels?</h1><p class="caption">Preliminary scaffold-disjoint ESOL evaluation · CPU · five seeds · no clinical claim</p>'+chart+''.join(paras[1:])+'</main></body></html>'
Path("research-brief.html").write_text(page)
