for (const node of document.querySelectorAll('.eq')) {
  katex.render(node.textContent, node, { displayMode: true, throwOnError: false });
}
