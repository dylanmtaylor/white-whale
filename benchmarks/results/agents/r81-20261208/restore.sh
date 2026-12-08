#!/bin/bash
# r78: production restore = model-cli stop, then model-cli switch dsv41-flash-rust (session.sh's restore_production runs this).
model-cli stop
model-cli switch dsv41-flash-rust
