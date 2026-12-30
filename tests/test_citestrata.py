"""Exercise the public replay and library API without downloading model weights."""
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app, service
from scripts.verify_citestrata import verify


def test_research_claims():
    verify()


def test_library_app_identity_and_bad_mode():
    with patch.object(service, 'build_sample_index') as startup, TestClient(app) as client:
        startup.assert_called_once()
        version = client.get('/api/version').json()
        assert version['name'] == 'CiteStrata'
        assert version['answer_mode'] == 'extractive'
        assert '<title>CiteStrata</title>' in client.get('/').text
        assert client.post('/api/search', json={'question': 'How?', 'search_mode': 'typo'}).status_code == 400


def test_readme_figure_matches_sources():
    from scripts.plot_citestrata import chart, ROOT
    assert (ROOT / "docs/figures/answer-f1.svg").read_text(encoding="utf-8") == chart()


def test_public_navigation():
    import re
    from scripts.verify_citestrata import ROOT
    for relpath in ['README.md', 'CHANGELOG.md', 'docs/REPRODUCE.md', 'docs/SMOKE.md',
                    'docs/SCIENTIFIC_FINAL.md', 'artifacts/README.md']:
        page = ROOT / relpath
        for link in re.findall(r'\]\(([^)]+)\)', page.read_text(encoding="utf-8")):
            if not link.startswith(('https://', '#')):
                assert (page.parent / link).is_file(), (page, link)


def test_smoke_notebook_accepts_github_wrapper(tmp_path):
    import ast
    import json
    import shutil
    import zipfile
    from pathlib import Path
    from scripts.verify_citestrata import ROOT

    path = ROOT / 'notebooks/PaperLens_Final_Smoke.ipynb'
    code = ''.join(json.loads(path.read_text(encoding='utf-8'))['cells'][4]['source'])
    functions = [f for f in ast.parse(code).body if isinstance(f, ast.FunctionDef)
                 and f.name in {'code_root', 'stage_code'}]
    scope = dict(Path=Path, zipfile=zipfile, shutil=shutil)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), scope)
    for i, prefix in enumerate(('', 'citestrata-1.0.0/')):
        source = tmp_path / f'example{i}.zip'
        with zipfile.ZipFile(source, 'w') as archive:
            for name in ['paperlens_scientific/engine.py', 'scripts/scientific_benchmark_v5.py',
                         'requirements-scientific-app.txt']:
                archive.writestr(prefix + name, 'fixture')
        target = tmp_path / f'result{i}'
        scope['stage_code'](source, target)
        assert (target/'paperlens_scientific/engine.py').read_text() == 'fixture'


def test_unknown_paper_scope_is_a_client_error():
    from api.paper_service import InvalidPaperSelection

    with patch.object(service, 'build_sample_index'), patch.object(
        service, 'search', side_effect=InvalidPaperSelection('Unknown papers: missing')
    ), TestClient(app) as client:
        response = client.post('/api/search', json={
            'question': 'How?', 'paper_titles': ['missing'], 'search_mode': 'hybrid'
        })
        assert response.status_code == 400
        assert 'Unknown papers' in response.json()['detail']
