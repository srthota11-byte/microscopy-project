# Security and responsible publication

A local scientific imaging analysis and benchmark tool; unpublished experiments and source microscopy data are private.

## Private information and local use

Do not commit unpublished lab images, specimen identifiers, individual animal/sample metadata, ND2 or OME-TIFF source acquisitions, model checkpoints, research notebooks containing raw observations, login tokens, or derived results without explicit permission. Test with synthetic or appropriately licensed public reference data. Public benchmark accuracy is not proof of accuracy on lab specimens.

## Reporting security issues

While this repository is private, contact the repository owner through an existing private communication channel. If it becomes public, configure GitHub private vulnerability reporting or provide a suitable private contact method. Do not post credentials, sensitive data, or exploit details in public issues.

## Publication checklist

- [ ] Verify Git history and tracked working tree with a secret scanner, including all branches/tags intended for release.
- [ ] Check for real account data, confidential lab information, personally identifiable metadata, and unsafe screenshots.
- [ ] Review dependency advisories, test results, branch protection, and GitHub Actions permissions.
- [ ] Verify dataset and third-party asset licenses and secure written permission for any unpublished research material.
- [ ] Reproduce the documented demo with **only fictional/synthetic or approved public** data.
- [ ] Decide source license intentionally; absence of a license is not an open-source grant.
- [ ] Keep this repository private until release checks pass. Changing visibility can expose prior commit history.

A scanner only catches recognizable patterns. Do not rely on it to determine whether images, data, or unpublished research may be shared.
