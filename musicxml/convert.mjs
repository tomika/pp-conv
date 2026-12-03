import { readFileSync } from "node:fs";
import { convertMusicXmlData } from "./musicxml-import.ts";

try {
  const score = process.argv[2];
  const { abc, warnings } = convertMusicXmlData(readFileSync(score), ".mxl");
  // Audiveris calls an unnamed part "Voice". abcjs would engrave that label on each system.
  const excerpt = abc.replace(/^T:\r?\n/m, "").replace(/^V:[^\r\n]*/gm, (line) =>
    line.replace(/[ \t]+s?nm="Voice"(?=[ \t]|$)/g, ""));
  process.stdout.write(JSON.stringify({ abc: excerpt, warnings }));
} catch (error) {
  process.stderr.write(`${error.message}\n`);
  process.exitCode = 1;
}
