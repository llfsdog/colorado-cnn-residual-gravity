# Provenance and packaging checks

- `documents.json`: fingerprints of the final Word manuscript and response letter; documents are external.
- `external_engines.json`: numerical engine fingerprints; engine source is not redistributed.
- `files.json`: every release file except this manifest itself, with SHA-256, size and original source where applicable.
- `validation_*.json`: checks actually performed on the assembled copy; see `../docs/VALIDATION.md`.

`modified_for_release` marks any byte change, including portable paths, documentation and
line endings. It does not imply a change to the numerical method. Original paths are relative
to the author workspace, not required runtime paths. Files with no earlier source are explicitly
identified as packaging documentation/helpers or newly generated validation records.

Major adaptations: configurable input/output roots; exact saved-split loading; five-seed distance
defaults; one-hot configurations and grouped masks; current plotting sources; missing imports/output-directory fixes;
portable MATLAB environment configuration; and clear separation of the final sample from
historical/conditional diagnostic tables. The terrain preprocessing helper extracts notebook
cells. Existing author license is unchanged. Training/model/physics kernels were copied directly.

Original result arrays were opened read-only for validation, with separate temporary output
folders. Packaging uses the revised manuscript and response and does not launch training.
