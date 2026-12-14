---
name: notebook-to-rst-conversion
description: Convert a Jupyter notebook into an exact RST documentation example, including its embedded supporting image files and examples toctree registration. Trigger this whenever converting a notebook to RST documentation.
domain: documentation.notebooks
version: 1.0.0
---

# Notebook to RST Conversion

This skill converts an existing Jupyter notebook into a documentation example while preserving the notebook's prose and code exactly. The resulting RST must not paraphrase markdown sections or change code cells.

## Core Directives

- **Copy markdown sections exactly.** Preserve wording, capitalization, punctuation, spacing, line breaks where practical, and even intentional misspellings or comments.
- **Copy code cells exactly.** Do not edit, clean up, refactor, or add code comments unless the user explicitly requests code changes.
- **Preserve notebook order.** Place markdown and code cells in their original sequence.
- **Convert structure only.** Translate notebook formatting into RST constructs without changing the text's meaning or source content.
- **Add a Colab badge under the title.** Place a `|Colab Badge|` substitution immediately below the RST title and define it with `../img/colab-badge.svg`, targeting the source notebook at `https://colab.research.google.com/github/brendanhasz/probflow/blob/main/notebooks/<source notebook filename>`.
- **Extract every embedded PNG output.** Save notebook images as supporting files beneath `docs/examples/img/<notebook-name>/`.
- **Register the example.** Add the generated RST file to `docs/examples/examples.rst` in a logical position.
- **Use the uv environment** for scripts and documentation builds.

## Conversion Rules

### 1. Read the Source Notebook

Open the source notebook and identify:

- Markdown cells and their exact text.
- Python code cells and their exact source.
- Markdown sections that should become RST headings.
- Code cell outputs containing `image/png` data.
- The notebook name and intended output RST filename.

For a notebook named `FittingANormalDistribution.ipynb`, the conventional RST filename is `docs/examples/fitting_a_normal_distribution.rst`.

### 2. Preserve Markdown as RST Narrative

Keep each markdown cell as the same narrative content in RST.

- Retain inline code with RST double backticks when possible.
- Retain markdown italics/bold using equivalent RST formatting.
- Convert inline markdown math delimited by one pair of dollar signs to the RST `:math:` role. For example, `$x$` becomes `:math:\`x\``.
- Convert display markdown math delimited by `$$` to a `.. math::` directive without changing the mathematical expression.
- Translate headings into RST headings.
- Do not merge, summarize, rename, or rewrite sections.
- Do not improve grammar or spelling from the notebook.

Example:

```markdown
# Missing Data Imputation
```

becomes:

```rst
Missing Data Imputation
=======================
```

For a notebook subheading:

```markdown
## Generating Data
```

becomes:

```rst
Generating Data
---------------
```

Add the Colab badge immediately below the converted title. Use the source notebook filename in the Colab URL.  For example:

```rst
Missing Data Imputation
=======================

|Colab Badge|

.. |Colab Badge| image:: ../img/colab-badge.svg
    :target: https://colab.research.google.com/github/brendanhasz/probflow/blob/main/notebooks/MissingDataImputation.ipynb
```

The title can be followed by the badge on a separate line rather than displayed inline. Always use `../img/colab-badge.svg` for example RST files and preserve the repository owner, branch, and `notebooks/` path in the target URL.

### 3. Preserve Code Cells Exactly

Wrap each code cell source in an RST code block:

```rst
.. code-block:: python3

    <exact indented code cell source>
```

Every line must be indented consistently inside the code block. Do not apply formatting, rename variables, remove comments, or change notebook code.

### 4. Insert Supporting Images

Extract each image from notebook outputs in notebook order. Number them according to their output position:

```text
docs/examples/img/<rst-name>/output_1.png
docs/examples/img/<rst-name>/output_2.png
docs/examples/img/<rst-name>/output_3.png
```

Place each image directly after the code or markdown cell that produced it:

```rst
.. image:: img/<rst-name>/output_1.png
   :width: 70%
   :align: center
```

Choose widths consistent with nearby examples. If a notebook plot has no useful rendered meaning or is visibly an empty/duplicate figure, ask before omitting it. Otherwise, preserve it.

### 5. Include Repository Macros

Add the same macro include used by existing example RST files:

```rst
.. include:: ../macros.hrst
```

### 6. Register the Example

Add the RST stem to `docs/examples/examples.rst` in the `toctree`:

```rst
   missing_data_imputation
```

Use the same ordering conventions as the surrounding examples unless the user specifies another order.

### 7. Extract Images

Use the workspace environment for extraction. For example:

```bash
uv run python - <<'PY'
import base64
import json
from pathlib import Path

notebook = Path("notebooks/Example.ipynb")
out_dir = Path("docs/examples/img/example")
out_dir.mkdir(parents=True, exist_ok=True)

with notebook.open() as file:
    data = json.load(file)

count = 0
for cell in data["cells"]:
    for output in cell.get("outputs", []):
        image = output.get("data", {}).get("image/png")
        if image:
            count += 1
            (out_dir / f"output_{count}.png").write_bytes(base64.b64decode(image))

print(f"Extracted {count} images")
PY
```

## Validation

After creating or editing the RST file:

1. Inspect the generated page for missing images or altered notebook prose/code.
2. Build the documentation through uv:

```bash
uv run --extra docs sphinx-build -b dummy docs /tmp/probflow-docs-dummy
```

or use the project target:

```bash
make docs
```

3. The build must report no RST warnings from the new page or its image references.
4. Check the scoped diff with:

```bash
git --no-pager diff --stat -- docs/examples/<rst-name>.rst docs/examples/examples.rst docs/examples/img/<rst-name>
```

Do not change unrelated files.
