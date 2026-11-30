#!/usr/bin/env bash
# Assemble the Colab job folder for ftjob.sh (plans/fast-tiers.md) from the local sources. Run in WSL.
# usage: mk_job.sh [job dir, default ~/loup_ft/job]
set -eu
WT=/mnt/d/Margraf/LoupMD-fasttiers
J=${1:-$HOME/loup_ft/job}
SRC=$HOME/loup_dc/water_fix_src/job      # trainer, its library, water data of the wtrain rounds
INT=$HOME/loup_dc/int_44                 # engine built from the release head's sources (p44)
PYX=${PYX:-/home/fzwin/environments/mace_cueq_latest/bin/python}
[ -e "$J" ] && { echo "$J exists: pass a new directory"; exit 1; }
mkdir -p "$J"/{lib/rt,lib/trainer,lib/cubins,data/water,data/sto,students,py}
cp -r "$SRC/tpy" "$J/"
cp "$INT/build/sm_80/libloupmd.so" "$J/lib/"
cp "$INT"/cubins/*.cubin "$J/lib/cubins/"
cp "$SRC/lib/trainer/libloup_lrsk_full_train_v3.so" "$J/lib/trainer/"
cp "$SRC/lib/rt/libcudart.so.13" "$J/lib/rt/"
tar -C "$WT" --exclude=__pycache__ -cf - loupmd loupgym | tar -C "$J/py" -xf -
cp "$SRC/data/water.extxyz" "$J/data/"
cp "$SRC/labels/train_aug.xyz" "$SRC/labels/close_test.xyz" "$SRC/data/water_ds/valid.xyz" \
    "$SRC/data/water_ds/teacher-test.xyz" "$J/data/water/"
cp "$HOME/loup-s-phase1/sto320/sto_train_allgreen_ei.xyz" "$J/data/sto/train.xyz"
cp "$HOME/loup-s-stage0/sto320/base-labels-v2/valid.xyz" "$HOME/loup-s-stage0/sto320/base-labels-v2/teacher-test.xyz" \
    "$J/data/sto/"
cp "$HOME/loup-s-phase1/final_fast50/water_zG.pt" "$J/students/W0.pt"
cp "$HOME/loup-s-phase1/final_fast50/sto_final.pt" "$J/students/S0d.pt"
cd "$J"
for s in W0 S0d; do  # bundles from the release head's exporter, the same one that exports the new students
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 PYTHONPATH=$J/py "$PYX" -m loupmd.export.ilmlip --checkpoint "students/$s.pt" \
        --output "students/$s.loup" 2>&1 | grep -v -i warn | tail -1
done
cp "$WT"/tools/fasttiers/{ftbench.py,ftools.py,check_split.py,ftjob.sh} "$J/"
sed -i 's/\r$//' "$J"/*.py "$J"/*.sh
chmod +x "$J"/*.sh
md5sum "$HOME/loup-s-phase1/final_fast50/water_zG.loup" students/W0.loup "$HOME/loup-s-phase1/final_fast50/sto_final.loup" \
    students/S0d.loup
du -sh "$J" "$J"/*
