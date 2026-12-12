"""Package canonical grader sources and hash both student description formats."""
import hashlib
import json
from pathlib import Path
import zipfile
from handout_markdown import markdown


def check_templates(value, path):
    """Reject private model state, including cached tensors in nested templates."""
    if isinstance(value, dict):
        if value.get('rewardLearning'):
            raise ValueError(f'Trained reward-learning state outside the authorized student checkpoint: {path}')
        if value.get('type') in ('weight', 'bias'):
            numbers = value.get('params', {}).get('value', {}).get('data', [])
            if not all(number in (0, 1) for number in numbers):
                raise ValueError(f'Possible trained parameters in {path}')
        if 'nodes' in value and 'edges' in value:
            # Check the node and edge records themselves. Input constants and
            # zeroed parameter shapes under params.value are part of the wiring.
            for group in ('nodes', 'edges'):
                for item in value[group]:
                    fields = {'value', 'grad', 'cache', 'localDerivative'}.intersection(item)
                    if fields:
                        raise ValueError(f'Cached {group} fields {sorted(fields)} in {path}')
        for child in value.values():
            check_templates(child, path)
    elif isinstance(value, list):
        for child in value:
            check_templates(child, path)


def write_manifest(base):
    packages = list((base / 'Gradescope').glob('*.zip'))
    assert len(packages) == 1, f'Expected one current package: {base}'
    files = [packages[0], base / 'description.html', base / 'description.md']
    config = json.loads((base / 'reference/data.json').read_text())
    if config.get('checkpoint'):
        files.append(base / config['checkpoint']['file'])
    manifest = {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (base / 'reference/package-sha256.json').write_text(json.dumps(manifest, indent=2) + '\n')


def package_assignment(name, version):
    base = Path(__file__).resolve().parents[2] / 'assignments' / name
    source, reference = base / 'source', base / 'reference'
    data_file = reference / 'data.json'
    check_templates(json.loads(data_file.read_text()), data_file)
    (base / 'description.md').write_text(markdown((base / 'description.html').read_text()))
    # The directory identifies a lesson; the config retains its recipe version.
    # This keeps upload names stable when a recipe is revised.
    grade = base / 'Gradescope' / f'gradescope-{name}.zip'
    grade.parent.mkdir(parents=True, exist_ok=True)
    files = ['setup.sh', 'run_autograder', 'runner.py', 'grader.py']
    for helper in ('graph_eval.py', 'reward_eval.py'):
        if (source / helper).exists():
            files.append(helper)
    with zipfile.ZipFile(grade, 'w', zipfile.ZIP_DEFLATED) as archive:
        for filename in files:
            archive.write(source / filename, filename)
        archive.write(reference / 'data.json', 'data.json')
    with zipfile.ZipFile(grade) as archive:
        assert set(archive.namelist()) == set(files) | {'data.json'}
        assert (archive.getinfo('run_autograder').external_attr >> 16) & 0o111
    write_manifest(base)
    print(grade)
