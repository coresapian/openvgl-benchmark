# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

- Security: pin and hash-verify the VGGT-Omega checkpoint and load it with weights_only, verify the OpenVGL upstream commit and weight hashes before execution, bound PLY reading, quote shell variables and propagate failures, pin dependencies, and add a test suite.
