# Printstar 00095-CVE calibration reference

This fixture supplies matched front and back product photos and published garment
measurements for the Stage 2.1 calibration test.

## Product

- Brand/model: Printstar 00095-CVE, 5.6 oz heavyweight T-shirt
- Reference size: L
- Colour shown in the matched product photos: blue
- Front photo: `slide_img_01.jpg`
- Back photo: `slide_img_03.jpg`

The photos are served by the product listing below. The test script downloads them
to this directory on first use and reuses the local copies on later runs. They are
not committed to this repository.

## Published size-L measurements

| Measurement | Value |
| --- | ---: |
| Body length | 74 cm |
| Flat body width | 55 cm |
| Shoulder width | 50 cm |
| Sleeve length | 22 cm |

The calibration API currently expects the full chest circumference. The product
chart publishes flat body width, so the test derives the circumference as:

`55 cm front width + 55 cm back width = 110 cm`

The front/back split assumes the shirt's two body widths are approximately equal.
The source does not publish a separate full-circumference figure. No waist value is
provided, so the test does not invent one.

## Important test limitation

The size chart is for size L, but the product listing does not specify which size
is worn in the displayed front/back photos. The images are also worn product
photographs rather than flat-lay garment photographs. Pose, perspective, fabric
folds, and the unknown photographed size can therefore affect detected pixel
measurements.

Treat this as a better-matched, measured reference fixture—not as ground-truth
proof that the image-derived pattern is physically exact. The shared-scale
calibration formula remains unchanged; the length error is a diagnostic.

## Sources

- Product listing and size chart:
  https://kyoyupublish-onde.com/goods/original-tshirts/printstar-00095/
- Front photo:
  https://kyoyupublish-onde.com/wp/wp-content/themes/welcart_basic-child/images/page/goods/original-tshirts/printstar-00095/slide_img_01.jpg
- Back photo:
  https://kyoyupublish-onde.com/wp/wp-content/themes/welcart_basic-child/images/page/goods/original-tshirts/printstar-00095/slide_img_03.jpg
- Additional product specification and size chart:
  https://artshirts-factory.com/wp/wp-content/uploads/2021/02/00095-CVE_NEW.pdf

The photos and product specification remain the property of their respective
rights holders. They are fetched from the source listing at test time rather than
redistributed in this repository.
