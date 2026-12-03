# MusicXML to ABC

The TypeScript adapter, XML query adapter and xml2abc-js 122 come from
PraiseProjector's `public/musicxml` at revision `10963cf8507a54c790d628bac57faca25b9dc863`.
The relative import extensions and an explicit property declaration let Node run the sources directly.
The converter is distributed under the GNU Lesser General Public License.
See [the vendor notes](vendor/README.md) and [license](vendor/COPYING.LESSER).

`convert.mjs` accepts an Audiveris MXL file and returns JSON with abcjs-compatible
ABC and the converter's warnings. The runtime dependencies are locked in `package-lock.json`.
