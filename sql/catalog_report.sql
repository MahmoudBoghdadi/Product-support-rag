-- name: listings
select count(*) as listings from products;

-- name: listings_that_disagree
select
    count(distinct product_id) as listings,
    count(distinct case when kind = 'number' then product_id end) as two_numbers,
    count(distinct case when kind = 'yes_no' then product_id end) as yes_and_no,
    round(100.0 * count(distinct product_id) / (select count(*) from products), 1) as percent
from spec_groups
where disagrees;

-- name: specs_that_disagree_most
select
    a.label,
    count(*) as listings_with_spec,
    sum(g.disagrees) as disagree,
    round(100.0 * sum(g.disagrees) / count(*), 1) as percent
from spec_groups g
join attributes a using (attribute_id)
where not a.internal and g.kind <> 'text'
group by a.attribute_id
having count(*) >= 1000
order by percent desc
limit 15;

-- name: classes_that_disagree_most
with per_listing as (
    select product_id, max(disagrees) as disagrees
    from spec_groups
    group by product_id
)
select
    p.class,
    count(*) as listings,
    round(100.0 * sum(l.disagrees) / count(*), 1) as percent
from per_listing l
join products p using (product_id)
group by p.class
having count(*) >= 300
order by percent desc
limit 15;
