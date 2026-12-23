# Quarto and Sphinx integration

Plotato ships native integrations for Sphinx (`plotato.sphinx_ext`) and Quarto (`plotato.quarto`). Neither integration requires Matplotlib.

## Sphinx extension

Add `plotato.sphinx_ext` to your `conf.py` file.

```python
extensions = [
    "plotato.sphinx_ext",
]

plotato_formats = ["svg", "pdf"]
plotato_dpi = 150
plotato_include_source = False
plotato_pre_code = "import numpy as np\nimport plotato as plt\n"
plotato_rcparams = {}
plotato_interactive = False
plotato_fail_on_error = True
```

The extension sets `parallel_read_safe = True` and `parallel_write_safe = True`. It isolates `plotato.rc` per directive and restores the prior `rc` state even if a snippet raises an error.

### Configuration values

| Option | Default | Effect |
| --- | --- | --- |
| `plotato_formats` | `["svg", "pdf"]` | Output formats to render (`svg`, `png`, `pdf`, `html`, or `embed`) |
| `plotato_dpi` | `150` | Raster DPI for PNG outputs |
| `plotato_include_source` | `False` | Render the Python code block above the figure by default |
| `plotato_pre_code` | `"import numpy as np\nimport plotato as plt\n"` | Setup code run when a fresh snippet namespace starts |
| `plotato_rcparams` | `{}` | Temporary `plotato.rc` overrides applied during directive execution |
| `plotato_interactive` | `False` | Emit interactive HTML embeds by default |
| `plotato_fail_on_error` | `True` | Stop the build on directive errors when `True`, or emit a warning block when `False` |
| `plotato_output_dir` | `None` | Optional custom directory for generated figure artifacts |

### Inline figures and external scripts

Use the `.. plotato::` directive (or its alias `.. plotato-plot::`) to render inline code.

```rst
.. plotato::
   :include-source:
   :caption: Damped cosine response
   :alt: Damped cosine curve from 0 to 10
   :width: 80%
   :align: center

   x = np.linspace(0, 10, 300)
   fig, ax = plt.subplots(figsize=(5.5, 3.2))
   ax.plot(x, np.exp(-0.25 * x) * np.cos(2 * x), label="response")
   ax.format(xlabel="Time ($t$)", ylabel="Amplitude ($y$)", legend="ur")
```

To render an external script, pass its path as the directive argument. The extension resolves paths relative to the current document (or relative to `srcdir` when prefixed with `/`), blocks traversal outside `srcdir`, and registers the script as a Sphinx build dependency.

```rst
.. plotato:: scripts/demo_wave.py
   :include-source:
   :caption: Figure generated from scripts/demo_wave.py
```

### Directive options

| Option | Values | Effect |
| --- | --- | --- |
| `:include-source:` | Flag or `true`/`false` | Show the Python source block next to the figure |
| `:format:` | `svg`, `png`, `pdf`, `html`, `embed`, or comma list | Override `plotato_formats` for this directive |
| `:dpi:` | Positive number | Override `plotato_dpi` for this directive |
| `:caption:` | Text | Wrap the output in a figure node with a caption |
| `:alt:` | Text | Set alternative text for accessibility and text builds |
| `:width:` | CSS or Sphinx length | Set figure width (for example `80%` or `500px`) |
| `:align:` | `left`, `center`, `right`, `top`, `middle`, `bottom` | Align the figure or image |
| `:class:` | Space-separated CSS classes | Attach custom CSS classes to the node |
| `:context:` | Empty, `reset`, or `close-figs` | Share variables across directives in the same document |
| `:nofigs:` | Flag | Run code to populate `:context:` without emitting images |
| `:interactive:` | Flag or `true`/`false` | Emit an interactive HTML embed on HTML builds |

### Shared context within one document

Add `:context:` to reuse variables across blocks on the same page. Context state stays isolated to that document and never leaks to other documents.

```rst
.. plotato::
   :context: reset
   :nofigs:

   t = np.linspace(0, 2 * np.pi, 200)
   signal = np.sin(t)

.. plotato::
   :context:

   fig, ax = plt.subplots(figsize=(5, 3))
   ax.plot(t, signal)
   ax.format(xlabel="Phase ($t$)", ylabel="Signal ($y$)")

.. plotato::
   :context: close-figs

   fig, ax = plt.subplots(figsize=(5, 3))
   ax.plot(t, np.cos(t))
   ax.format(xlabel="Phase ($t$)", ylabel="Derivative ($y'$)")
```

Use `:context: reset` to clear the document namespace before a block runs. Use `:context: close-figs` to keep variables and close earlier figures.

### Interactive HTML embeds with one shared runtime

Set `:interactive:` (or `:format: html`) to emit interactive hover and zoom figures on HTML builds. Each figure uses `fig.to_embed_html(include_js=False)`. The extension writes `plotato-embed-runtime.js` once to `_static/` and adds it with `app.add_js_file` only on pages that contain interactive plots. This avoids repeating the ~99 KB JS runtime on pages with multiple figures.

```rst
.. plotato::
   :interactive:
   :format: html,pdf
   :caption: Interactive in HTML, vector PDF in LaTeX

   x = np.linspace(0, 4 * np.pi, 250)
   fig, ax = plt.subplots(figsize=(6, 3.2))
   ax.plot(x, np.sin(x), label="sin")
   ax.plot(x, np.cos(x), label="cos")
   ax.format(xlabel="Phase ($x$)", ylabel="Value ($y$)", legend="ur")
```

### Multi-format builds and incremental caching

When `plotato_formats` includes both `svg` and `pdf`, Sphinx selects SVG for HTML builders and PDF for LaTeX builders. Typst and text builders also receive matching static outputs or alt text. For cross-builder builds, use `svg,pdf` (static) or `html,pdf` (interactive). Setting `pdf` alone targets LaTeX builders, and setting `html` alone emits a text caption or alt fallback on non-HTML builders.

The extension names each artifact `plotato_<docname>_<hash>.<ext>` using a SHA-256 hash of the code, setup code, context history, formats, DPI, `rcparams`, and Plotato version. When those inputs do not change, the next build reuses the cached files and skips snippet execution and rendering.

## Quarto integration

Quarto runs Python cells through a Jupyter kernel and reads rich MIME bundles. Both `Figure` and `FacetGrid` expose `_repr_mimebundle_`, `_repr_svg_`, `_repr_png_`, `_repr_pdf_`, and `_repr_html_`.

### Automatic Quarto figure sizing and format

Call `plt.enable_quarto()` in a setup cell. Plotato reads `QUARTO_FIG_WIDTH`, `QUARTO_FIG_HEIGHT`, `QUARTO_FIG_DPI`, and `QUARTO_FIG_FORMAT` from the environment and applies them to `plt.rc`. Invalid or non-finite environment values raise `ValueError`.

````markdown
---
title: "Sensor Calibration"
format:
  html: default
  pdf: default
  typst: default
fig-width: 6
fig-height: 3.5
fig-dpi: 300
---

```{python}
#| echo: false
import numpy as np
import plotato as plt

plt.enable_quarto()
```

```{python}
#| label: fig-calibration
#| fig-cap: "Measured sensor response across temperature steps."
x = np.linspace(0, 10, 120)
fig, ax = plt.subplots()
ax.plot(x, 1.0 - np.exp(-0.4 * x))
ax.format(xlabel="Time ($t$)", ylabel="Response ($V$)")
fig
```
````

To inspect active Quarto environment variables directly, call `plt.quarto_figure_options()`. To restore the prior `rc` and display state, call `plt.disable_quarto()`.

### Interactive HTML with static print fallbacks

Wrap any `Figure` or `FacetGrid` in `plt.quarto_embed(fig)` or pass `interactive=True` to `plt.enable_quarto()`.

````markdown
```{python}
import numpy as np
import plotato as plt

plt.enable_quarto(interactive=True, include_js_once=True)

x = np.linspace(0, 2 * np.pi, 200)
fig1, ax1 = plt.subplots()
ax1.plot(x, np.sin(x))
ax1.format(xlabel="Angle ($x$)", ylabel="Amplitude ($y$)")
plt.quarto_embed(fig1, width="100%")
```

```{python}
fig2, ax2 = plt.subplots()
ax2.plot(x, np.cos(x))
ax2.format(xlabel="Angle ($x$)", ylabel="Amplitude ($y$)")
plt.quarto_embed(fig2, width="100%")
```
````

The first embed in a Quarto HTML render emits `plt.embed_html_script_tag()` once. Later embeds emit only the figure fragment (`include_js=False`). For PDF, Typst, or DOCX output, `quarto_embed` provides PDF, SVG, and PNG entries in `_repr_mimebundle_`.

Call `plt.reset_quarto_runtime()` to reset the per-document runtime tracker. Run it between separate renders in the same Python process.

### Facet grids and journal presets in Quarto papers

Combine `plt.enable_quarto(journal=...)` with `plt.facet()` to produce publication-sized multi-panel figures directly in `.qmd` manuscripts.

````markdown
```{python}
import numpy as np
import plotato as plt

plt.enable_quarto(journal="nature", columns=2)

rng = np.random.default_rng(7)
n = 120
data = {
    "dose": np.tile(np.linspace(0, 5, 30), 4),
    "effect": np.concatenate([
        np.tanh(np.linspace(0, 3, 30)) + 0.08 * rng.normal(size=30)
        for _ in range(4)
    ]),
    "cohort": np.repeat(["Cohort A", "Cohort B"], 60),
    "arm": np.tile(np.repeat(["Control", "Treated"], 30), 2),
}

g = plt.facet(
    data,
    x="dose",
    y="effect",
    col="cohort",
    hue="arm",
    kind="scatter",
)
g.format(xlabel="Dose ($c$)", ylabel="Effect ($E$)")
g
```
````

Because `FacetGrid` implements `_repr_mimebundle_`, Quarto renders `g` using the active format and journal settings without calling `g.fig`.
