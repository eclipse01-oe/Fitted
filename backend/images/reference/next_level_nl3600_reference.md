# Next Level Apparel NL3600 reference garment

This is a matched front/back flat-lay image pair for the same side-seamed,
crew-neck, short-sleeve T-shirt product style.

## Files

- `next_level_nl3600_front.jpg` — front flat-lay product view.
- `next_level_nl3600_back.jpg` — back flat-lay product view.

Download them with:

```bash
python scripts/fetch_reference_garment.py
```

Image source: [The Clothing Space — Next Level 3600 White](https://www.theclothingspace.com/products/next-level-3600-unisex-cotton-t-shirt-white).

## XL manufacturer measurements used as reference

The SanMar NL3600 product specification lists:

| Dimension | Size XL | Metric |
|---|---:|---:|
| Chest width, laid flat, one inch below armhole | 24 in | 60.96 cm |
| Back body length, high-point shoulder to hem | 31 in | 78.74 cm |
| Set-in sleeve length | 9 in | 22.86 cm |

Source: [SanMar NL3600 specification and measurements](https://www.sanmar.com/p/11018_Cream/specSheetMeasurements).

The set-in sleeve measurement runs from centre-back neck, through the shoulder point,
to the sleeve hem. It is **not** the straight shoulder-to-cuff chord measured by the
current image-guided check, so it is deliberately not inserted into the manifest as
`sleeve_length`.

## Accuracy limitation

The manufacturer publishes a size chart, but the catalogue images do not identify the
size of the pictured specimen. The XL values are therefore useful as a documented
scale reference for testing the pipeline, not ground-truth measurements of the exact
image specimen. The manifest records their sources as `size_chart` and
`manufacturer_spec`; the input normalizer retains that provenance and warns that
scale is estimated.

For production-quality calibration, measure the exact physical shirt shown in the
front and back photographs with a tape measure. At minimum, measure flat chest width
and back body length. Additional direct dimensions such as shoulder width, sleeve
length, sleeve opening, armhole and side-seam lengths provide stronger validation of
inferred construction geometry.
