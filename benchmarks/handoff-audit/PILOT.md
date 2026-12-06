# Runner preflight failure retained

The first runner wrote its request inside the immutable package. Native integrity checks rejected the undeclared file before any intended intervention. The request now lives outside the package.

The complete first attempt is in pilot-results.json. It is excluded from the completed experiment denominator because the declared intervention was not reached. No production code or protocol thresholds changed.
