#!/bin/bash



python3 37_runDataBg.py --ch base_ljObjCut  --hist signal_plots --run_2mu --no-data --no-bgs

python3 37_runDataBg.py --ch cr_Zmumu_noLJ_noVeto_Zmu  --hist signal_plots --no-data --bgs DYJetsToLL_M10to50 DYJetsToLL_M50 --max_files_bg 500

python3 37_runDataBg.py --ch dy_jets_quark  --hist signal_plots --no-data --bgs DYJetsToLL_M10to50 DYJetsToLL_M50 --max_files_bg 500

python3 37_runDataBg.py --ch cr_1LJ_Zmumu_cosmicVeto  --hist egm_ljSpread_e  

python3 37_runDataBg.py --ch base_ljDisplacementIso  --hist egm_ljSpread_e  







