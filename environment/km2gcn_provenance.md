# `km2gcn` source and attribution

The mediation analysis loads `km2gcn` from a user-modified fork:

- Modified source (bug-fix/debug fork, as reported by the study author): https://github.com/Barry-Xiao/km2gcn
- Original upstream R package: https://github.com/juanbot/km2gcn
- Original algorithm publication: Botía JA, Vandrovcova J, Forabosco P, Guelfi S, D'Sa K, United Kingdom Brain Expression Consortium, Hardy J, Lewis CM, Ryten M, Weale ME. *An additional k-means clustering step improves the biological features of WGCNA gene co-expression networks.* BMC Systems Biology. 2017;11:47. https://doi.org/10.1186/s12918-017-0420-6

## Suggested manuscript acknowledgment

> WGCNA module assignments were refined using `km2gcn` (Botía et al., 2017).
> The analysis used a locally modified `km2gcn` fork addressing a debugging
> issue, available at https://github.com/Barry-Xiao/km2gcn (derived from the
> original project at https://github.com/juanbot/km2gcn).

The modification description and exact commit SHA require author confirmation.
Running the `environment-info` chunk in the mediation Rmd creates
`environment/mediation/km2gcn_installed_provenance.csv`, which queries the
installed package DESCRIPTION for `RemoteSha`/`GithubSHA1` when available.
A release should identify the specific source commit and describe the actual
code change; a package version string alone does not identify the patched code.
Do not claim the original authors authored or verified the fork's fix.
