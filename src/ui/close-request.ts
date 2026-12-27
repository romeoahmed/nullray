/**
 * Keep one native close watcher for each opening of a custom surface.
 * Syncing a render revision must leave its place in the browser's close
 * order unchanged. The browser manages auto popovers and modal dialogs.
 */
export function watchClose(signal: AbortSignal, close: () => void) {
  let watcher: CloseWatcher | undefined;
  return (open: boolean) => {
    if (open === Boolean(watcher)) {
      return;
    }
    if (open) {
      watcher = new CloseWatcher({ signal });
      watcher.addEventListener("close", close);
    } else {
      watcher?.destroy();
      watcher = undefined;
    }
  };
}
