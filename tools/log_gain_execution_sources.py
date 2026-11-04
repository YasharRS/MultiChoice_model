"""Separate host-side source upload/server verification adapters for three jobs."""
from pathlib import Path
from tools.recurrence_image_sources import edited


def materialize(root):
    root=Path(root)
    upload=edited((root/'tools/upload_v30_native_image_sources.py').read_text(encoding='utf-8'),[
        ("len(manifest['jobs'])!=6","len(manifest['jobs'])!=3",1)])
    verify=edited((root/'tools/verify_population_gain_submission.py').read_text(encoding='utf-8'),[
        ('tools.population_gain_api','tools.log_gain_native_api',1),
        ("len(manifest['jobs'])!=6","len(manifest['jobs'])!=3",1),
        ('current_population_gain_v30','current_log_gain_confirmation_v30',1),
        ("job['population_gain_design']","job['log_gain_design']",1)])
    for name,value in [('tools/upload_log_gain_sources.py',upload),('tools/verify_log_gain_submission.py',verify)]:
        path=root/name
        if path.exists() and path.read_bytes()!=value:raise ValueError('Preserve host execution source')
        if not path.exists():path.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
