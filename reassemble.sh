#!/bin/bash
# Reassemble model.safetensors from split parts
cat model.safetensors.part_* > model.safetensors
echo "Done: model.safetensors reassembled"
