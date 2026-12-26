create table products (
    product_id     integer primary key,
    name           text not null,
    class          text not null,
    category       text not null,
    description    text not null,
    rating_count   integer,
    average_rating real,
    review_count   integer
);

create table attributes (
    attribute_id integer primary key,
    name         text not null unique,  -- as supplied, e.g. seatheight-floortoseat
    label        text not null,         -- seat height (floor to seat)
    unit         text,                  -- only where the listings' own text confirms it
    internal     integer not null       -- 1 = supplier bookkeeping, never shown to a customer
);

create table specs (
    product_id   integer not null references products,
    attribute_id integer not null references attributes,
    value        text not null,
    number       real,                  -- null when the value is not a plain number
    primary key (product_id, attribute_id, value)
) without rowid;

-- One row per spec of a product. A spec "disagrees" when the listing gives two
-- different numbers for it, or answers both yes and no. Several text values
-- (colors, materials) are a normal list, so they are not counted.
create view spec_groups as
select
    s.product_id,
    s.attribute_id,
    count(*) as n_values,
    case
        when min(s.value in ('yes', 'no')) = 1 then 'yes_no'
        when count(s.number) = count(*) then 'number'
        else 'text'
    end as kind,
    count(*) > 1 and (min(s.value in ('yes', 'no')) = 1 or count(s.number) = count(*)) as disagrees
from specs s
group by s.product_id, s.attribute_id;
