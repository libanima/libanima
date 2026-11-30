# Interchange fixtures

These small assets were created for libanima and use the project's MPL-2.0 license.

- `arm.asf` and `arm.amc`: a two-segment arm with four poses at 30 Hz, including a nonzero bone axis. They demonstrate parsing and coordinate conventions, not captured human motion. Segment lengths are 0.4 m and 0.3 m. The declared ASF length factor is 0.0254, giving a metre scale of 1 under the default Acclaim inches convention.
- `prop.obj`, `prop.mtl`, and `prop.png`: a concave planar polygon with UVs, a diffuse material, and an original 2 × 2 texture. OBJ coordinates are interpreted as metres by this example.

Keep each asset's companion files together. Use an explicit ASF path and sampling rate for an AMC from another source. Imported third-party assets retain their own licenses.
