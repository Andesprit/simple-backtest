// Read any day of the account chart with a pointer or the arrow keys.
for (const box of document.querySelectorAll(".explore")) {
  const series = JSON.parse(box.querySelector(".series").textContent);
  const plots = [...box.querySelectorAll(".chart-plot")];
  const cursors = plots.map((plot) => plot.querySelector(".cursor"));
  const fields = [...box.querySelectorAll("[data-read]")];
  const last = series.x.length - 1;
  let at = last;

  const show = (row, visible) => {
    at = Math.max(0, Math.min(last, row));
    for (const field of fields) field.textContent = series[field.dataset.read][at];
    cursors.forEach((cursor, i) => {
      cursor.hidden = !visible;
      cursor.style.transform = `translateX(${series.x[at] * plots[i].clientWidth}px)`;
    });
  };
  const nearest = (share) => {
    let low = 0;
    let high = last;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (series.x[middle] < share) low = middle + 1;
      else high = middle;
    }
    return low > 0 && share - series.x[low - 1] < series.x[low] - share ? low - 1 : low;
  };

  for (const plot of plots) {
    const follow = (event) => {
      const edge = plot.getBoundingClientRect();
      show(nearest((event.clientX - edge.left) / edge.width), true);
    };
    plot.addEventListener("pointermove", follow);
    plot.addEventListener("pointerdown", follow);
    plot.addEventListener("pointerleave", () => show(last, false));
  }
  box.addEventListener("keydown", (event) => {
    const jump = event.shiftKey ? 20 : 1;
    const next = { ArrowLeft: at - jump, ArrowRight: at + jump, Home: 0, End: last }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    show(next, true);
  });
  box.addEventListener("blur", () => show(last, false));
}
