#!/bin/bash

pyenv local 3.12.3

# create venv for this project -- make venv for this project the gen_analysis venv
ln -s ~/venv/gen_analysis ./.venv
#python3 -m venv .venv

echo "----------------------------------------"
echo "Setup complete!"
echo "To activate your sandbox, run this command:"
echo "source .venv/bin/activate"
echo "----------------------------------------"
