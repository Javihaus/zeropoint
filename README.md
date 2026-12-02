<div align="center">

<img src="https://raw.githubusercontent.com/Javihaus/zeropoint/main/assets/brand/zeropoint-mark-256.png" width="20%">

<br><br>

# ZeroPoint: a CPU-first, deterministic energy-based decision model


<br>

[![PyPI](https://img.shields.io/pypi/v/zeropoint?style=flat-square&labelColor=1C1C1E&color=D8D4CC&logo=pypi&logoColor=white&label=PyPI&cacheSeconds=3600)](https://pypi.org/project/zeropoint/)
[![Docs](https://img.shields.io/badge/docs-javihaus.github.io-D8D4CC?style=flat-square&labelColor=1C1C1E&color=D8D4CC&logo=materialformkdocs&logoColor=white)](https://javihaus.github.io/zeropoint/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.12992-D8D4CC?style=flat-square&labelColor=1C1C1E&color=D8D4CC&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2611.12992)
[![License](https://img.shields.io/badge/license-Apache--2.0-D8D4CC?style=flat-square&labelColor=1C1C1E&color=D8D4CC&logo=apache&logoColor=white)](https://github.com/Javihaus/zeropoint/blob/main/LICENSE)

[![Tests](https://img.shields.io/github/actions/workflow/status/Javihaus/zeropoint/tests.yml?branch=main&style=flat-square&labelColor=1C1C1E&logo=githubactions&logoColor=white&label=tests)](https://github.com/Javihaus/zeropoint/actions/workflows/tests.yml)
[![SLSA 3](https://img.shields.io/badge/SLSA-Build%20L3-D8D4CC?style=flat-square&labelColor=1C1C1E&color=D8D4CC)](https://slsa.dev)
[![OpenSSF Scorecard](https://img.shields.io/ossf-scorecard/github.com/Javihaus/zeropoint?style=flat-square&labelColor=1C1C1E&color=D8D4CC&label=OpenSSF%20Scorecard)](https://scorecard.dev/viewer/?uri=github.com/Javihaus/zeropoint)

<br>

</div>

ZeroPoint is a small energy-based model. It measures how well each option fits the text and compares it with a fixed
level, zero, that stands for *none of these*. An option that fits no better than zero gets almost no probability,
so ZeroPoint can answer *none* with confidence.

<br>
<div align="center">

   <img src="https://raw.githubusercontent.com/Javihaus/zeropoint/main/assets/zeropoint-demo.gif" width="100%" alt="A Python file open in VS Code. ZeroPoint reads four support tickets and picks password reset, change address and cancel subscription, and marks the ticket about pizza as to review, each decision in under 12 ms">

</div>
<br>

## Benchmark

Every case is a text and a list of options. In half of them one option is right; in the other half none is, and the
right answer is *none*. The cases come from three tests that no model is likely to have seen in training: 900 cases
in all, 450 of them with no right option. A system that ran on a GPU sits in a grey box.

<div align="center">

   <img src="https://raw.githubusercontent.com/Javihaus/zeropoint/main/assets/accuracy-chart.png" width="100%" alt="Right decision against time per decision: ZeroPoint 57.6% in 42 ms on a CPU; Strands Decider 58.6% in 93 ms on a GPU and 6.8 s on a CPU; Clef-flash 53.3% in 156 ms on a GPU; Jev 57.6% in 149 ms; Claude 57.0 to 60.3% in 0.8 to 2.1 s; GPT-6 and 6.1 58.0 to 59.9% in 1.6 to 2.3 s; Laya 49.9%; Semantic Router 19.4%; zero-shot NLI 20.7%">

</div>

The share of right decisions, *none* included, is about the same for the best systems: 57.6% for ZeroPoint, 58.6% for
Strands Decider, 57.0 to 60.3% for Claude, 57.6% for Jev. A random guess, with *none* counted as one more option, is
right in about 13% of the cases. When one option is right, ZeroPoint finds it less often than Strands Decider
(43.8% against 58.4%). What separates the systems is the time they take and how they are wrong.

<div align="center">

   <img src="https://raw.githubusercontent.com/Javihaus/zeropoint/main/assets/silent-mistakes-chart.png" width="100%" alt="Silent mistakes against time per decision: ZeroPoint 1.3% in 42 ms on a CPU; Claude 0.9 to 1.8% in 0.8 to 2.1 s; Strands Decider 0.0%, in 93 ms on a GPU and 6.8 s on a CPU; Clef-flash 5.8% in 156 ms on a GPU; Jev 11.8% in 149 ms; GPT-6 and 6.1 22.7 to 26.0%; zero-shot NLI 22.2%">

</div>

A **silent mistake** is picking an option with at least 90% confidence when none is right. ZeroPoint makes one in 1.3% of
those cases and takes 42 ms on a 2-core CPU. Claude 5.5, through its API, makes them in 0.9 to 1.8% and takes 0.8 to
2.1 s. Strands Decider 2B makes none, and takes 93 ms on a GPU and 6.8 s on a CPU. Jev makes them in 11.8% and takes
149 ms. GPT-6 and 6.1 make them in 23 to 26% and take 1.6 to 2.3 s, and zero-shot NLI in 22% and 1.7 s.

Every table, the results per test, the machines and the scripts to repeat each run are in
[BENCHMARK.md](https://github.com/Javihaus/zeropoint/blob/main/BENCHMARK.md).

<br>

## ZeroPoint at a glance

<table>
<tr>
<th width="25%">Size</th>
<th width="25%">Latency</th>
<th width="25%">Deterministic</th>
<th width="25%">Multilingual</th>
</tr>
<tr>
<td valign="top"><h3>89 MB, no GPU</h3><sub>The model ships inside the package: nothing is downloaded at run time. Strands Decider needs 4.8 GB and a GPU; Clef-flash 19 GB.</sub></td>
<td valign="top"><h3>42 ms on a CPU</h3><sub>Median on the benchmark above, on 2 CPU cores. On another 2-core CPU, ZeroPoint 1.1, which has the same size and speed as 2.0, takes 18 ms per decision and Strands Decider 6.8 s.</sub></td>
<td valign="top"><h3>Same input, same answer</h3><sub>The order of the options never changes the decision; Strands Decider's changes in 7% of cases, and in 13% of support tickets whose own queue is not on the list. Same decisions on Linux, macOS and Windows, tested on every change.</sub></td>
<td valign="top"><h3>25 languages</h3><sub>EU languages in the Latin script, plus Catalan, Basque and Galician.</sub></td>
</tr>
</table>

<br>


Routing a support ticket, finding the intent behind a request, sending a document to the right process: each means picking one option from a list. A classifier always picks something, even when the right option is not on the list or the text has nothing to do with the task. ZeroPoint can answer *none*, and the probability of *none* comes out of the same calculation as the probability of each option.

<br>

## Quick start


1. Install the package:
   
```python
pip install zeropoint
```

2. Import it.


```python
from zeropoint import ZeroPoint

zp = ZeroPoint()
zp.decide("Can you move 200 euros from my savings to my checking account?",
          ["transfer", "balance", "pay bill"])
```

3. Output.

```ruby
transfer  0.63  █████████████·······
balance   0.09  ██··················
pay bill  0.02  ····················
none      0.27  █████···············
→ transfer · 14 ms
```

<br>



### When none of the options fits, ZeroPoint says so:

```python
zp.decide("Set an alarm for 6:30 tomorrow morning", ["transfer", "balance", "pay bill"])
```

```ruby
pay bill  0.00  ····················
transfer  0.00  ····················
balance   0.00  ····················
none      1.00  ████████████████████
→ none · 14 ms
```

<br>

### The options can be any short text, in any of the supported languages:

```python
zp.decide("Me han cobrado dos veces la suscripción de marzo, ¿podéis devolverme el duplicado?",
          ["facturación", "soporte técnico", "recursos humanos"])
```

```ruby
facturación       0.67  █████████████·······
soporte técnico   0.00  ····················
recursos humanos  0.00  ····················
none              0.33  ███████·············
→ facturación · 22 ms
```

<br>

## Integration

ZeroPoint runs in your process: one call per decision, no network, no GPU, no service to run.
In a routing pipeline, gate on confidence: auto-route above your threshold and escalate the rest
to human review.

```python
d = zp.decide(text, ["transfer", "balance", "pay bill"])

if d.choice is None or d.confidence < 0.5:
    send_to_person(text)        # no option fits, or ZeroPoint is not sure enough
else:
    route(text, d.choice)       # e.g. "transfer"
```

The right threshold depends on what a wrong action costs you; pick it on a few hundred of your own labelled texts.

| Attribute | Description |
|---|---|
| `choice` | the chosen option, or `None` when *none* is the most probable answer |
| `confidence` | probability of `choice` (of *none* when `choice` is `None`) |
| `p_none` | probability that none of the options fits |
| `probabilities` | probability of each option, in the order you gave them; with `p_none` they add up to 1 |
| `depths` | how strongly the text belongs to each option (near 0: not at all) |
| `text_truncated` | `True` if the text was longer than ZeroPoint reads (192 word pieces) and its end was ignored |
| `options_truncated` | options longer than 16 word pieces, whose end was ignored |
| `blocks` | how many reads of 20 options the list needed |
| `latency_ms` | time the decision took |

<br>

> [!NOTE]
> For many texts, `zp.decide_many(texts, options)` takes one list of options for all texts, or one list per text.
Each text is computed on its own, so every result is exactly what `decide` gives for that text alone. Lists can be of any length. ZeroPoint reads the options in blocks of 20 together with the text, and every option's probability comes from one distribution over the whole list.

<br>

> [!TIP]
> The option `ZeroPoint(threads=2)` sets how many CPU threads the encoder uses. The decisions do not depend on it.

<br>

## Calibration

You can calibrate ZeroPoint on your own labelled data, on a CPU.

```python
# Option 1: CPU-only PyTorch, without the GPU libraries
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Option 2: adds PyTorch and onnx; deciding never needs them
pip install "zeropoint[fit]"        
```

```python
""" Labels: the right option for each text, or None for 'none of these' """
mine, report = zp.fit(texts, labels)  
mine.save("my-model")

zp = ZeroPoint("my-model")

print(report["before"], report["after"])
```

> [!NOTE]
> `fit` keeps 20% of your examples apart and reports how the model does on them before and after. Same data, same
seed and same number of threads give the same model, bit for bit. On the support-ticket tests above, 300 labelled tickets raised the share of right queues from 26% to 38% when the queue is on the list, and from 30% to 46% against unrelated texts. Confident answers when the ticket's own queue is missing went from 2% to 0%. A fit is 200 steps and takes about 4 to 12
minutes on 2 CPU threads, depending on the CPU.

> [!WARNING]
> With few examples the held-out part is small, and the report's numbers move a lot by chance. `fit` and
`recalibrate` warn when fewer than 50 examples are held out.

> [!TIP]
> If your labels are already the ones ZeroPoint knows and you only want to move the balance between acting and
answering *none*, `zp.recalibrate(texts, labels)` refits just two numbers, in seconds, without PyTorch.

<br>

## How it works

<div align="center">

<img src="https://raw.githubusercontent.com/Javihaus/zeropoint/main/assets/how-it-works.png" width="75%" alt="Which team should handle the message: Can I change my delivery address? The options Billing and Technical are energy wells; None of these is the flat ground at energy zero. The text rests on the ground, at the zero point, so ZeroPoint answers none with 0.96, while softmax splits it between billing 0.55 and technical 0.45.">

</div>

ZeroPoint is an energy-based model, in the sense of LeCun et al. (2006) ¹. It does not write an answer. It gives each option an energy: a number that measures how compatible the option is with the text, low when they fit and high when they do not. Training shapes these energies, pushing down the energy of the right option and pushing up the energy of the others. The text and all the options are read together, in one pass of a small multilingual encoder, so each option is measured against the text and against the other options.

Energies become probabilities with Boltzmann’s rule, the rule physics uses for a system in equilibrium: the lower the energy of a state, the more probable it is. A classifier applies the rule to the options alone, so one of them always wins, even when the text has nothing to do with any of them. ZeroPoint adds one more state, *none of the options*, with its energy fixed at zero: the flat ground around the wells the options form. Each option counts only by how far it falls below that ground. An option that does not fall below it gets nothing, however many such options there are, and *none* gets its probability in the same step as every option.

<br>

<sub>¹ Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato and F. J. Huang, <a href="https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf">A Tutorial on Energy-Based Learning</a>, in <i>Predicting Structured Data</i>, MIT Press, 2006.</sub>

<br>

## Citation

```bibtex
@software{marin_zeropoint_2026,
  author = {Marín, Javier},
  title  = {ZeroPoint: a CPU-first, energy-based decision model},
  year   = {2026},
  url    = {https://github.com/Javihaus/zeropoint}
}
```

<br>

## License

ZeroPoint was trained only on data whose licence allows commercial use:

| Data | Licence |
|---|---|
| CLINC150 | CC BY 3.0 |
| Banking77, MASSIVE (English and Spanish) | CC BY 4.0 |
| Bitext customer support, banking, insurance and telco | CDLA-Sharing 1.0 |
| Jira, MongoDB, Red Hat, Qt and Apache issues from The Public Jira Dataset | CC BY 4.0 |
| 5,000 examples written for this project | Apache 2.0 |

No data with a non-commercial licence was used for training, and none of the test texts above is in the training
data. Details, with the criteria used to write the 5,000 examples, in
[docs/training-data.md](https://github.com/Javihaus/zeropoint/blob/main/docs/training-data.md).

The code is Apache 2.0. The model is built on
[multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (MIT licence); the notices are in
[NOTICE](https://github.com/Javihaus/zeropoint/blob/main/NOTICE). The visual identity (the sphere and the zero
point, the colours, the type and the chart style) is defined in
[DESIGN.md](https://github.com/Javihaus/zeropoint/blob/main/DESIGN.md).

<br>

<div align="center">

<sub>Copyright Javier Marín, 2026</sub>

</div>
