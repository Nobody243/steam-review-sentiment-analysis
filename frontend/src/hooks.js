import { useEffect, useRef, useState } from "react";

// Runs an async loader whenever deps change; ignores answers that arrive out of order.
export function useLoad(loader, deps) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const ticket = useRef(0);
  useEffect(() => {
    const mine = ++ticket.current;
    setState((s) => ({ ...s, loading: true, error: null }));
    loader()
      .then((data) => { if (mine === ticket.current) setState({ data, error: null, loading: false }); })
      .catch((error) => { if (mine === ticket.current) setState({ data: null, error: error.message, loading: false }); });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}

export function useDebounced(value, delay = 300) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(timer);
  }, [value, delay]);
  return debounced;
}
