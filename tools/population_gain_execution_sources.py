"""Local finite controller/submission audit, separate from immutable worker code."""
from pathlib import Path
from tools.recurrence_image_sources import edited


def controller(root):
    raw=(Path(root)/'tools/monitor_v30_native_images.py').read_text(encoding='utf-8')
    return edited(raw,[
        ("record=work/'v30_image_controller.json'", "record=work/'population_gain_controller.json'",1),
        ("logs=work/'v30_image_controller_logs'", "logs=work/'population_gain_controller_logs'",1),
        ("[('precision','tools/collect_synaptic_images.py'),('recurrence','tools/collect_recurrence_images.py')]", "[('population','tools/collect_population_gain.py')]",1),
        ("'v30_native_banks_verified'", "'population_gain_native_bank_verified'",1),
        ("'awaiting_ownTRAIN_choice_and_matched_observer_fitting'", "'awaiting_registered_innerTRAIN_population_weights_and_choice_guards'",1),
    ])


def submission(root):
    raw=(Path(root)/'tools/verify_nmda_charge_image_submission_api01.py').read_text(encoding='utf-8')
    return edited(raw,[
        ('from tools.nmda_charge_image_api import read,bind,DESIGN','from tools.population_gain_api import read,bind,DESIGN',1),
        ("len(manifest['jobs'])!=4", "len(manifest['jobs'])!=6",1),
        ("job.get('current_NMDA_area_image_v29')", "job.get('current_population_gain_v30')",1),
        ("job['nmda_image_design']", "job['population_gain_design']",1),
    ])


def materialize(root):
    root=Path(root)
    for name,fn in [('tools/monitor_population_gain.py',controller),('tools/verify_population_gain_submission.py',submission)]:
        value=fn(root);target=root/name
        if target.exists():
            if target.read_bytes()!=value:raise ValueError('Preserve changed local execution source')
        else:target.write_bytes(value)


if __name__=='__main__':materialize(Path(__file__).resolve().parents[1])
