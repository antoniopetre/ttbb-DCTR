# # Create datasets in CR ttbb
BASEDIR=/afs/cern.ch/work/g/gbonomel/higgs/ttbb-DCTR
EOSDIR=/eos/cms/store/group/phys_higgs/ttHbb/ntuples/ttHbb_export/training_5wps_multiplewp/no_triggerSF/semilep_channel/dctr_inputs/dctr_datasets

python $BASEDIR/scripts/dataset/parquet_to_dctr.py --cfg $BASEDIR/parameters/spanet_run3/data_preprocessing_compute_njet_reweighting.yaml -o $EOSDIR/dctr_dataset_5j3b_1L.parquet 
    
