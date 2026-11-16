# # Create datasets in CR ttbb
BASEDIR=/afs/cern.ch/work/g/gbonomel/higgs/ttbb-DCTR
EOSDIR=/eos/cms/store/group/phys_higgs/ttHbb/ntuples/ttHbb_export/training_5wps_multiplewp/no_triggerSF/dilep_channel/3j3b/dctr_inputs/dctr_datasets

python $BASEDIR/scripts/dataset/parquet_to_dctr_chunked.py --cfg $BASEDIR/parameters/spanet_run3/data_preprocessing_compute_njet_reweighting.yaml -o $EOSDIR/dctr_dataset_3j3b_2L.parquet 
    
