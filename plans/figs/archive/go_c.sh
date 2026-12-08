#!/bin/bash
export MSYS_NO_PATHCONV=1
wsl -e bash -c "cd /mnt/d/Margraf/LoupMD-fasttiers/plans/figs && /home/fzwin/environments/mace_cueq_latest/bin/python pareto_2dec_c.py"
