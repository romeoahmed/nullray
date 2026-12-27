/**
 * Read the executing device once. The worker can report this plain record
 * without exposing GPU handles or asking the browser for a second adapter.
 */
export function deviceProfile(device: GPUDevice) {
  const { vendor, architecture, device: model, description } = device.adapterInfo;
  return {
    adapter: { vendor, architecture, device: model, description },
    enabledFeatures: [...device.features].toSorted(),
    maxDimension: device.limits.maxTextureDimension2D,
  } as const;
}

export type DeviceProfile = ReturnType<typeof deviceProfile>;

/**
 * Request a device using WebGPU core features and default limits.
 *
 * @returns A caller-owned device to destroy after dependent resources are released.
 * Rejects when WebGPU or an adapter is unavailable, or the device request fails.
 * This is not a preflight for every browser API used by the application.
 */
export async function requestDevice(): Promise<GPUDevice> {
  if (!navigator.gpu) {
    throw new Error(
      "WebGPU is unavailable. Open Nullray in a current browser with WebGPU enabled.",
    );
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    throw new Error("No WebGPU adapter is available.");
  }
  return adapter.requestDevice();
}

/**
 * Observe the first uncaptured GPU error or device loss on a borrowed device.
 *
 * @returns A disposable subscription and a promise that resolves with the failure.
 * Dispose before destroying the device so intentional teardown is not reported.
 * Captured error scopes remain the caller's responsibility; the promise never rejects.
 */
export function watchDevice(device: GPUDevice) {
  const subscription = new AbortController();
  const { signal } = subscription;
  const { promise, resolve } = Promise.withResolvers<Error>();
  device.addEventListener(
    "uncapturederror",
    (event) => {
      event.preventDefault();
      resolve(new Error(`GPU execution failed: ${event.error.message}`));
    },
    { signal },
  );
  void device.lost.then((info) => {
    if (!signal.aborted) {
      resolve(
        new Error(`The graphics device was lost. Retry to restore this view. ${info.message}`),
      );
    }
    return undefined;
  });
  return {
    failure: promise,
    [Symbol.dispose]() {
      subscription.abort();
    },
  };
}

/**
 * Finish and submit the encoder with a copy of the entire borrowed COPY_SRC buffer.
 * Decode synchronously into independent data. Destroying the staging buffer
 * unmaps it, so the returned value must not retain any view of the mapping.
 */
export async function submitAndReadBuffer<T>(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  output: GPUBuffer,
  decode: (bytes: ArrayBuffer) => T,
): Promise<T> {
  using owned = new DisposableStack();
  const staging = owned.adopt(
    device.createBuffer({
      size: output.size,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    }),
    (buffer) => buffer.destroy(),
  );
  encoder.copyBufferToBuffer(output, staging);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  return decode(staging.getMappedRange());
}

/**
 * Compile WGSL on a borrowed device and preserve source-located error messages.
 *
 * @returns A shader module when compilation reports no errors; pipeline validation
 * still occurs separately. Rejects on compilation errors or native API failures.
 */
export async function compileShader(
  device: GPUDevice,
  source: string | Readonly<Record<string, string>>,
  label: string,
): Promise<GPUShaderModule> {
  const code = typeof source === "string" ? source : Object.values(source).join("\n");
  const module = device.createShaderModule({ code, label });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((message) => message.type === "error");
  if (errors.length > 0) {
    const location = (line: number) => {
      if (typeof source !== "string") {
        for (const [file, text] of Object.entries(source)) {
          const count = text.split("\n").length;
          if (line <= count) {
            return `${file}:${line}`;
          }
          line -= count;
        }
      }
      return `${label}:${line}`;
    };
    throw new Error(
      errors
        .map((message) => `${location(message.lineNum)}:${message.linePos} ${message.message}`)
        .join("\n"),
    );
  }
  return module;
}
