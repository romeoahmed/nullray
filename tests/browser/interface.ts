import { test as base } from "vitest";
import { page } from "vitest/browser";

import markup from "../../index.html?raw";
import { element } from "../../src/ui/elements.ts";

import "../../src/ui/style.css";

const template = new DOMParser().parseFromString(markup, "text/html");
const app = element(template, "#app", HTMLElement);

export const test = base.extend("root", ({ onTestFinished }) => {
  const root = document.importNode(app, true);
  document.body.append(root);
  onTestFinished(() => root.remove());
  return root;
});

export const button = (name: string) => page.getByRole("button", { name, exact: true });

/** A disclosure is identified by the field it reveals, including while collapsed. */
export const section = (field: string) =>
  page.elementLocator(element(document, `details:has(#${field}) > summary`, HTMLElement));
