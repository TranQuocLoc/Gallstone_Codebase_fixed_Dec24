"""Re-run the whole analysis in order, then rebuild the all-in-one notebook.

    python run_all.py            all tables and figures (identical on every run, fixed random seeds)
    python run_all.py --timing   also re-measure training/inference times (machine-dependent, see README)

The notebooks are executed in place (their saved outputs are refreshed).
Console output of every step is saved to results/logs/<step>.txt
Last step: notebooks/00_full_analysis.ipynb is rebuilt from notebooks 01-02 and scripts 03-13 and executed,
so it always matches the separate files. Edit those files, not 00_full_analysis.ipynb.
"""
import ast, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'results' / 'logs'; LOGS.mkdir(parents=True, exist_ok=True)

NOTEBOOKS = ['notebooks/01_eda.ipynb', 'notebooks/02_modeling.ipynb']
SCRIPTS = ['scripts/03_baseline_classifiers.py', 'scripts/04_accuracy_vs_dimension.py',
           'scripts/05_tuning_and_statistics.py', 'scripts/06_screening_threshold.py',
           'scripts/07_fig_threshold.py', 'scripts/08_fig_odds_ratios.py', 'scripts/09_fig_pca_tsne.py',
           'scripts/10_efficiency_benchmark.py', 'scripts/11_fig_efficiency.py',
           'scripts/12_feature_stability.py', 'scripts/13_calibration_decision_curve.py']
TIMING = 'scripts/10_efficiency_benchmark.py'   # machine-dependent: run only with --timing
FULL = 'notebooks/00_full_analysis.ipynb'


def run(cmd, name, extra_env):
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', **extra_env}
    t0 = time.time()
    with open(LOGS / f'{name}.txt', 'w', encoding='utf-8') as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    print(f'{"ok  " if rc == 0 else "FAIL"} {name:32s} {time.time() - t0:6.0f} s', flush=True)
    if rc != 0:
        sys.exit(f'Step {name} failed, see results/logs/{name}.txt')


def execute_notebook(path):
    run([sys.executable, '-m', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
         '--ExecutePreprocessor.timeout=3600', path], Path(path).stem, {})


FIND_ROOT = ("ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] "
             "if (p / 'data' / 'gallstone_uci.csv').exists())  # project folder")
RESET = 'fresh_start()  # matplotlib default settings, as in a separate run of this file\n'
SETUP = '''# Helper for this all-in-one notebook (not part of the analysis)
import matplotlib as mpl, matplotlib.pyplot as plt
from pathlib import Path
from IPython.display import Image, display

def fresh_start():
    """Close open figures and restore matplotlib's default settings, so that every part draws its
    figures exactly as when its source file is run on its own."""
    plt.close('all'); mpl.rc_file_defaults()'''


def build_full_notebook():
    """Copy notebooks 01-02 and scripts 03-13, in run order, into notebooks/00_full_analysis.ipynb.
    The code is copied unchanged, except the line that locates the project folder."""
    import nbformat
    md, code_cell = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    parts, cells = [], []
    for path in NOTEBOOKS:
        nb = nbformat.read(ROOT / path, as_version=4)
        parts.append(nb.cells[0].source.splitlines()[0].lstrip('# '))
        first = True
        for c in nb.cells:
            if c.cell_type == 'markdown':
                cells.append(md(re.sub(r'^(#+) ', r'#\1 ', c.source, flags=re.M)))   # one heading level down
            elif c.cell_type == 'code':
                cells.append(code_cell((RESET if first else '') + c.source)); first = False
    for path in SCRIPTS:
        src = (ROOT / path).read_text(encoding='utf-8')
        first_sentence = re.split(r'\.\s', ' '.join(ast.get_docstring(ast.parse(src)).split()), maxsplit=1)[0]
        title = f"{Path(path).stem[:2]} — {first_sentence.rstrip('.')}"
        parts.append(title)
        if path == TIMING:
            cells.append(md(f'## {title}\nSource: `{path}`. **Not run in this notebook**: the times depend on the '
                            'computer and on what else is running. The values in the paper are in '
                            '`results/tables/efficiency_benchmark.csv`; to measure again, run '
                            f'`python run_all.py --timing`. The code is shown for reference.\n\n```python\n{src}```'))
            continue
        old = 'ROOT = Path(__file__).resolve().parents[1]'
        assert src.count(old) == 1, f'{path}: project-folder line not found'
        cells.append(md(f'## {title}\nSource: `{path}`'))
        cells.append(code_cell(RESET + src.replace(old, FIND_ROOT).rstrip()))
        figures = re.findall(r"'(fig_[a-z0-9_]+\.png)'", src)
        if figures:
            cells.append(code_cell('\n'.join(f"display(Image(filename=str(ROOT / 'results' / 'figures' / '{f}')))"
                                             for f in figures)))
    intro = ('# Full analysis in one notebook\n\n'
             'Every step of the analysis in the order used by `run_all.py`: the exploratory analysis '
             '(`notebooks/01_eda.ipynb`), the modeling notebook (`notebooks/02_modeling.ipynb`) and scripts '
             '`03` to `13`. The code is copied unchanged from those files (only the line that locates the project '
             'folder differs), so every number and figure here is the same as in the separate files.\n\n'
             '- This notebook is generated by `python run_all.py`. Edit the source files, not this notebook.\n'
             '- Running it from top to bottom regenerates every table and figure in `results/` '
             '(about 10 minutes on a laptop CPU).\n'
             '- Training and inference times are not measured again here (part 10).\n\n'
             '**Parts**\n\n' + '\n'.join(f'- {p}' for p in parts))
    full = nbformat.v4.new_notebook(cells=[md(intro), code_cell(SETUP)] + cells,
                                    metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                                                             'name': 'python3'}})
    nbformat.write(full, ROOT / FULL)


if __name__ == '__main__':
    t_all = time.time()
    for nb in NOTEBOOKS:
        execute_notebook(nb)
    for s in SCRIPTS:
        if s == TIMING and '--timing' not in sys.argv:
            continue
        run([sys.executable, s], Path(s).stem, {'MPLBACKEND': 'Agg'})
    build_full_notebook()
    execute_notebook(FULL)
    print(f'done in {(time.time() - t_all) / 60:.1f} min')
