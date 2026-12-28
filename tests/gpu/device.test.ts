import { expect, test } from "vitest";

import { requestDevice, watchDevice } from "../../src/gpu/device.ts";

test("uncaptured native GPU validation errors reach the device owner", async () => {
  using owned = new DisposableStack();
  const device = owned.adopt(await requestDevice(), (value) => value.destroy());
  const health = owned.use(watchDevice(device));
  // Deliberately invalid native usage; no error scope consumes the event.
  device
    .createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.STORAGE })
    .destroy();
  // Flush the native GPU timeline, as production does after each submission.
  await device.queue.onSubmittedWorkDone();
  await expect(health.failure).resolves.toBeInstanceOf(Error);
});

test("only active subscriptions report native device loss", async () => {
  const device = await requestDevice();
  const released = watchDevice(device);
  let reported = false;
  void released.failure.then(() => {
    reported = true;
    return undefined;
  });
  released[Symbol.dispose]();
  using active = watchDevice(device);
  device.destroy();
  // device.lost settles before the subscriptions can notify their owners.
  await expect(active.failure).resolves.toBeInstanceOf(Error);
  expect(reported).toBe(false);
});
