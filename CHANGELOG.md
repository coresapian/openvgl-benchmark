# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog, and this project adheres to Semantic Versioning.

## [Unreleased]

- Audit round 3: the shell trap on INT and TERM now exits the run instead of continuing to the next stage, with a signal test; the hashed install is split so requirements.lock holds only hashable entries and vggt-omega lives in requirements-vcs.txt at its pinned commit; the non-git upstream proof path is dropped entirely (git checkout only, bytecode caches excepted); make_media memory-maps its PLY input and its module-level work moved into main().

- Audit round 2: remove the self-attested upstream marker (git proof now includes ignored files; a non-git tree must match the committed tree manifest), require both OpenVGL weight files and record their hashes in the summary, pin the vggt-omega package by commit with a hashed requirements.lock (numpy pinned below 2 to satisfy it), lower the PLY vertex cap and memory-map the subsample, check the media PLY body size, trap and wait for the shell sampler, ignore media/, and guard umeyama against degenerate and non-finite inputs. Real-torch and shell end-to-end tests added.

- Security: pin and hash-verify the VGGT-Omega checkpoint and load it with weights_only, verify the OpenVGL upstream commit and weight hashes before execution, bound PLY reading, quote shell variables and propagate failures, pin dependencies, and add a test suite.
