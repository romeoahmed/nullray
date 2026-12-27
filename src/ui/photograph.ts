import { version } from "../../package.json";
import { photographSequence, sampleCounts } from "../gpu/imaging/sampling.ts";
import type { CompletedFrame, RenderEvent } from "../runtime/protocol.ts";
import type { Session } from "../scene/session.ts";
import { viewInput, decodePhotograph } from "../scene/view-codec.ts";
import type { SavedView } from "../scene/view.ts";
import { element } from "./elements.ts";

const percent = new Intl.NumberFormat("en", { style: "percent", maximumSignificantDigits: 3 });
const count = new Intl.NumberFormat("en");

/**
 * Bind both downloads to the same completed detector revision. Browser export
 * has its own SDR presentation, independent of the active monitor's range.
 */
export function bindPhotograph(
  root: HTMLElement,
  requestPNG: () => void,
  restore: (view: SavedView) => void,
  signal: AbortSignal,
) {
  const elementById = (id: string) => element(root, `#${id}`, HTMLElement);
  const panel = elementById("photo-status");
  const label = elementById("photo-label");
  const sampling = elementById("sampling-status");
  const progress = element(root, "#photo-progress", HTMLProgressElement);
  const png = element(root, "#export-photo", HTMLButtonElement);
  const json = element(root, "#export-record", HTMLButtonElement);
  const status = elementById("export-status");
  const file = element(root, "#load-photo", HTMLInputElement);
  const importing = elementById("record-status");
  const urls = new Map<string, string>();
  let current: Session;
  let ready:
    | { readonly revision: number; readonly basename: string; readonly record: Blob }
    | undefined;
  signal.addEventListener(
    "abort",
    () => {
      for (const url of urls.values()) {
        URL.revokeObjectURL(url);
      }
    },
    { once: true },
  );
  function download(extension: string, blob: Blob) {
    if (!ready) {
      return;
    }
    const prior = urls.get(extension);
    if (prior) {
      URL.revokeObjectURL(prior);
    }
    const href = URL.createObjectURL(blob);
    urls.set(extension, href);
    const link = document.createElement("a");
    link.href = href;
    link.download = `${ready.basename}.${extension}`;
    link.click();
  }
  png.addEventListener(
    "click",
    () => {
      png.disabled = true;
      status.textContent = "Encoding PNG…";
      requestPNG();
    },
    { signal },
  );
  json.addEventListener(
    "click",
    () => {
      if (ready) {
        download("json", ready.record);
        status.textContent = "JSON includes the inputs, sample sequence and coverage.";
      }
    },
    { signal },
  );
  file.addEventListener(
    "change",
    async () => {
      const chosen = file.files?.[0];
      if (!chosen) {
        return;
      }
      // An accepted edit or a newer file supersedes this read. Ordinary frame
      // completions do not change the session, even during live playback.
      const start = current;
      const data = await chosen.text().catch(() => undefined);
      if (file.files?.[0] !== chosen) {
        return;
      }
      file.value = "";
      if (signal.aborted || start !== current) {
        return;
      }
      if (data === undefined) {
        importing.textContent = "Could not read this photograph record.";
        return;
      }
      const decoded = decodePhotograph(data);
      if (decoded.kind === "view") {
        restore(decoded.value);
        importing.textContent = "Restored the recorded view and epoch.";
      } else {
        importing.textContent = decoded.error;
      }
    },
    { signal },
  );
  function reportProgress(fraction: number) {
    progress.value = fraction;
    label.textContent = `Photograph · ${Math.floor(100 * fraction)}%`;
  }
  return {
    progress: reportProgress,
    receive(event: Extract<RenderEvent, { type: "exported" | "export-error" }>) {
      if (ready?.revision !== event.revision) {
        return;
      }
      png.disabled = false;
      if (event.type === "exported") {
        download("png", event.blob);
        status.textContent = "SDR Display P3 PNG ready.";
      } else {
        status.textContent = event.message;
      }
    },
    update(
      session: Session,
      frame: CompletedFrame | undefined,
      nativeWidth: number,
      nativeHeight: number,
      failed: boolean,
    ) {
      current = session;
      panel.hidden = failed || session.motion !== "refining";
      if (ready && ready.revision === frame?.revision) {
        return;
      }
      ready = undefined;
      status.textContent = "";
      png.disabled = json.disabled = true;
      if (panel.hidden) {
        return;
      }
      if (!frame?.coverage) {
        sampling.textContent = "Scene edits restart sampling.";
        if (frame) {
          reportProgress(frame.samples / sampleCounts.photograph);
        } else {
          // A display edit can retain every ray. Only the next worker reply
          // knows how far the new revision has actually progressed.
          progress.removeAttribute("value");
          label.textContent = "Updating photograph…";
        }
        return;
      }
      progress.value = 1;
      const { revision, width, height, time, samples, coverage } = frame;
      const limited = width < nativeWidth || height < nativeHeight;
      label.textContent = `Photograph · ${width} × ${height}${limited ? " · device limit" : ""}`;
      const { unresolvedPixels, unresolvedSamples, pixels, extendedSamples } = coverage;
      const missing =
        unresolvedSamples === 0
          ? "All sampled rays resolved."
          : `${count.format(unresolvedPixels)} pixels with missing samples (${percent.format(unresolvedSamples / (pixels * samples))} of rays).`;
      const extended =
        extendedSamples === 0
          ? ""
          : ` ${count.format(extendedSamples)} samples used extended storage.`;
      sampling.textContent = `${samples} samples per pixel. ${missing}${extended}`;
      const metadata = {
        format: "nullray-photograph",
        version: 1,
        application: { name: "Nullray", version },
        view: viewInput({ ...session.view, time }),
        detector: { width, height, revision, samples, sequence: photographSequence, coverage },
        output: { format: "PNG", colorSpace: "Display P3", range: "SDR", bitsPerChannel: 8 },
      };
      ready = {
        revision,
        basename: `nullray-${width}x${height}-${revision}`,
        record: new Blob([JSON.stringify(metadata, null, 2) + "\n"], { type: "application/json" }),
      };
      png.disabled = json.disabled = false;
    },
  };
}
