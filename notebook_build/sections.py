"""Orchestrates the notebook cell builders, in execution order."""
import part1_intro_config
import part2_diagnostics_deps
import part3_preprocess
import part4_audit_meta
import part5_harmonize_split
import part6_data_aug
import part7_model
import part8_losses_align
import part9_train
import part10_explain_loc
import part11_calib_uncert
import part12_eval_stats
import part13_dataset_figs
import part14_journal_figs
import part15_smoke
import part16_full_reports


def build(md, code):
    part1_intro_config.add(md, code)
    part2_diagnostics_deps.add(md, code)
    part3_preprocess.add(md, code)
    part4_audit_meta.add(md, code)
    part5_harmonize_split.add(md, code)
    part6_data_aug.add(md, code)
    part7_model.add(md, code)
    part8_losses_align.add(md, code)
    part9_train.add(md, code)
    part10_explain_loc.add(md, code)
    part11_calib_uncert.add(md, code)
    part12_eval_stats.add(md, code)
    part13_dataset_figs.add(md, code)
    part14_journal_figs.add(md, code)
    part15_smoke.add(md, code)
    part16_full_reports.add(md, code)
