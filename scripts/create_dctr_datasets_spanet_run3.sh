# # Create datasets in CR ttbb
BASEDIR=/afs/cern.ch/work/g/gbonomel/higgs/ttbb-DCTR
EOSDIR=/eos/cms/store/group/phys_higgs/ttHbb/ntuples/ttHbb_export/training_multiplewp/promptMVA_e_mu/spanet_inference/model_2048/5fs_vs_4fs

python $BASEDIR/scripts/dataset/parquet_to_dctr.py --cfg $BASEDIR/parameters/spanet_run3/data_preprocessing_compute_njet_reweighting.yaml -o $EOSDIR/dataset_5FS_4FS.parquet 
    
