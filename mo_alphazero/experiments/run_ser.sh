#!/bin/bash
python run_experiment.py \
    --agent vec_mo_gz \
    --network vector \
    --environment mo_item_gathering \
    --utility leontief_item_gathering \
    --experiment local
