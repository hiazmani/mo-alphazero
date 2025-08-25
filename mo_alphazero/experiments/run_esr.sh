#!/bin/bash
python run_experiment.py \
    --agent dist_mo_gz \
    --network wgan \
    --environment mo_item_gathering \
    --utility leontief_item_gathering \
    --experiment hpc_synchronous
