# Platform Architecture Overview

Owner: Architecture group. For all employees.

## 1. Overview

The Lumora platform collects shipment and sales data from customers, processes it, and serves analytics dashboards and APIs.

## 2. Main Components

### 2.1 API Gateway

All external traffic enters through the API gateway, which handles authentication and rate limiting.

### 2.2 Ingestion Service

The ingestion service receives customer data files and events and writes them to the event bus.

### 2.3 Analytics Engine

The analytics engine reads from the event bus, computes metrics and stores results in PostgreSQL 17 and a columnar warehouse.

## 3. Regions

The platform runs in two regions, us-east and eu-west. Customer data stays in the region chosen in the customer contract.

## 4. Reliability Targets

The availability objective for the API is 99.95% per month. Dashboards target a 2-second load time at the 95th percentile.
